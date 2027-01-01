# Proposal: Benchmark Rust `gorgon` S* (`--tts-candidates`) vs. Single-Shot Pass@1 Uplift on `0.1.0` Weights

- **GitHub Issue:** `#666` (follow-up for closed `#553`, audit finding `REQ-74533152`)
- **Review Report:** `docs/reviews/2026-12-31-requirements.md`
- **Feature Matrix Row:** `HARNESS-8`

## Scope
1. Wire `S*` test-time scaling (`TtsArgs`: `--tts-candidates`, `--tts-debug-rounds`, `--tts-timeout-secs`, `--tts-test-cmd`, `--tts-critic-url`, `--tts-adaptive`) into `gorgon benchmark` (`harness/crates/gorgon-cli/src/main.rs`) and `BenchmarkOptions` / `run_benchmark` (`harness/crates/gorgon-agent/src/benchmark.rs`), recording optional per-task `TtsTelemetry` in `TaskExecutionResult`.
2. Add unit/integration tests verifying `gorgon benchmark` with `tts_candidates == 1` (single-shot) vs `tts_candidates > 1` (`S*` parallel candidate sampling + telemetry + validation).
3. Execute live `gorgon benchmark --stage mvp` with `--tts-candidates 1` vs `--tts-candidates 4` against `gorgon-serve --engine burn` on frozen `0.1.0` quantized weights on Apple Silicon Metal, check in raw JSON/JSONL metrics under `results/`, and record pass@1 uplift, token cost, and latency overhead in `docs/benchmarks.md` and `docs/feature-matrix.md` (`HARNESS-8`).

## Non-Goals
- **Model retraining or weight modification:** Uses the frozen `0.1.0` W4A16+KV8+INT8 Engram release bundle verbatim.
- **Cloud CUDA re-execution:** Runs locally on Apple Silicon Metal (`$0` GPU cost).
- **Auxiliary `MODEL-11` critic server:** Uses built-in execution-grounded fallback when `--tts-critic-url` is omitted.

## Capabilities
- `harness/execution-grounded-tts`

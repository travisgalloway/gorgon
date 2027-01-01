# Tasks: `tts-s-star-010-benchmark`

- [x] Wire `TtsConfig` and `CriticScorer` into `BenchmarkOptions`, `TaskExecutionResult`, and `run_benchmark` in `harness/crates/gorgon-agent/src/benchmark.rs` (plus `TtsArgs` on `Commands::Benchmark` in `harness/crates/gorgon-cli/src/main.rs`) and add unit tests covering `N=1`, `N=4` `S*` telemetry/selection, and invalid TTS config rejection.
- [x] Run `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test -p gorgon-agent -p gorgon-cli)` and rebuild release `gorgon` binary.
- [x] Run live `gorgon benchmark --stage mvp` with `--tts-candidates 1` vs `--tts-candidates 4` against `gorgon-serve --engine burn --device metal` on `0.1.0` weights and save `results/tts_s_star_010_n1.json` and `results/tts_s_star_010_n4.json`.
- [x] Record pass@1 uplift, token multiplier, and wall-clock latency cost in `docs/benchmarks.md` and update `docs/feature-matrix.md` (`HARNESS-8`).

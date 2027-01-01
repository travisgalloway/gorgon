## ADDED Requirements

### Requirement: Live 0.1.0 Multi-Turn Harness Benchmark Verification
The repository SHALL publish live, non-timed-out `gorgon benchmark` execution artifacts generated against frozen `0.1.0` quantized weights served via `gorgon-serve --engine burn` on macOS (Metal) and Linux (CUDA), with per-task JSONL records, `turns`/`tool_wall_s`/`failure_counts` telemetry, and `$0/hr` cloud pod teardown verification recorded in `results/` and `docs/benchmarks.md`.

#### Scenario: Live macOS Metal benchmark replaces timed-out harness artifact
- **WHEN** `gorgon benchmark --serve-url <url> --stage all` executes against `gorgon-serve --engine burn` loading `0.1.0` W4A16+KV8 weights on Apple Silicon Metal
- **THEN** `results/harness_benchmark.jsonl` and `results/harness_benchmark_macos_metal.json` record completed runs (`turns >= 1`, `status != "timed_out"`), per-task pass/fail verdicts, `tool_wall_s`, `failure_counts`, token totals, and wall-clock latency

#### Scenario: Live Linux CUDA benchmark completes with verified zero-cost teardown
- **WHEN** `gorgon benchmark --serve-url <url> --stage all` executes against `gorgon-serve --engine burn` on an ephemeral RunPod Linux CUDA host with `0.1.0` weights
- **THEN** `results/harness_benchmark_linux_cuda.json` and `results/harness_benchmark_linux_cuda.jsonl` are retrieved locally into `results/`, recorded in `docs/benchmarks.md`, and the RunPod pod is terminated with verified `Active pods (0)` (`$0/hr`)

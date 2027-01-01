# Tasks: `live-harness-e2e-benchmark`

- [x] Download frozen `0.1.0` quantized bundle (`s3://gorgon-training/releases/0.1.0/`) to `runs/releases/0.1.0/` and build release `gorgon-serve` (`--features metal`) and `gorgon` (`gorgon-cli`) binaries on macOS.
- [x] Run live `gorgon benchmark --stage all` against `gorgon-serve --engine burn` on macOS (Apple Silicon Metal) and capture non-timed-out transcripts in `results/harness_benchmark.jsonl` and `results/harness_benchmark_macos_metal.json`.
- [x] Provision an ephemeral RunPod Linux CUDA pod, build/run `gorgon-serve --engine burn` (`--features cuda`) + `gorgon benchmark --stage all` on `0.1.0` weights, retrieve `results/harness_benchmark_linux_cuda.json` & `results/harness_benchmark_linux_cuda.jsonl`, and verify `$0/hr` pod teardown (`0` active pods).
- [x] Update `docs/benchmarks.md` and `docs/feature-matrix.md` (`HARNESS-6`) with live macOS Metal and Linux CUDA benchmark tables, hardware/provenance notes, and `$0/hr` teardown confirmation.

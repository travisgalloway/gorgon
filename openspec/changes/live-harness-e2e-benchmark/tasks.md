# Tasks: `live-harness-e2e-benchmark`

- [ ] Run `gorgon benchmark` against live `0.1.0` weights via `gorgon-serve --engine burn` on macOS (Metal), Linux (CUDA), and Windows.
- [ ] Record non-timed-out multi-turn tool-call, edit, and test-execution results in `results/harness_benchmark.jsonl` and `docs/benchmarks.md`.
- [ ] Verify `$0/hr` cloud pod teardown if a cloud GPU host is used.

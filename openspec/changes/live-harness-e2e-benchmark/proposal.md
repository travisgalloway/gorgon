# Proposal: Run Live Multi-Turn Rust `gorgon` Harness E2E Benchmark on `0.1.0` Weights

- **Audit Finding ID:** `REQ-65307f00` (unmet acceptance criterion on closed `#427`)
- **Review Report:** `docs/reviews/2026-12-31-requirements.md`
- **Feature Matrix Row:** `HARNESS-6`

## Scope
Execute and record live multi-turn tool-calling coding benchmarks using the compiled Rust `gorgon` binary against live `0.1.0` weights served by `gorgon-serve --engine burn` across macOS, Linux, and Windows, replacing the timed-out (`results/harness_benchmark.jsonl`) and scripted dry-run artifacts.

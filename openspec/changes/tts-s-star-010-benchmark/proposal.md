# Proposal: Benchmark Rust `gorgon` S* (`--tts-candidates`) vs. Single-Shot Pass@1 Uplift on `0.1.0` Weights

- **Audit Finding ID:** `REQ-74533152` (unmet criterion 3 on closed `#553`)
- **Review Report:** `docs/reviews/2026-12-31-requirements.md`
- **Feature Matrix Row:** `HARNESS-8`

## Scope
Run the Rust `gorgon` CLI S* execution-grounded test-time scaling (`--tts-candidates N`) benchmark against single-shot (`N=1`) baseline on `0.1.0` weights (EvalPlus / HumanEval-TS / RepoBench) served via `gorgon-serve --engine burn`, logging pass@1 uplift and latency cost in `results/` and `docs/benchmarks.md`.

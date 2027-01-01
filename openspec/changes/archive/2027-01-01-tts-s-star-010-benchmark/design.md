# Design: `gorgon benchmark` S* Test-Time Scaling & `0.1.0` `N=1` vs `N=4` Benchmark

## Context
See `proposal.md` for motivation (`#666`, `REQ-74533152`). `Commands::Run` already flattens `TtsArgs` and dispatches `TtsOrchestrator` when `tts_config.candidates > 1`, but `Commands::Benchmark` and `BenchmarkOptions` / `run_benchmark` only execute single-shot `AgentRuntime`.

## Architecture & Flow

```mermaid
flowchart LR
    CLI["gorgon benchmark --tts-candidates N"] --> Opts["BenchmarkOptions<br/>tts_config: Option<TtsConfig><br/>tts_critic: Option<Arc<dyn CriticScorer>>"]
    Opts -->|"N == 1 or None"| Single["AgentRuntime::run"]
    Opts -->|"N > 1"| TTS["TtsOrchestrator::run_parallel / run_stateful"]
    Single --> Verify["task.verify_workspace(dir)"]
    TTS --> Verify
    Verify --> Summary["BenchmarkRunSummary<br/>TaskExecutionResult { ..., tts: Option<TtsTelemetry> }"]
    Summary --> Artifacts["results/tts_s_star_010_n1.json<br/>results/tts_s_star_010_n4.json<br/>docs/benchmarks.md"]
```

## Goals / Non-Goals

**Goals:**
- Expose `TtsArgs` on `Commands::Benchmark` in `harness/crates/gorgon-cli/src/main.rs` with identical validation and defaults (`--tts-candidates 1`) as `Commands::Run`.
- Add `tts_config: Option<TtsConfig>` and `tts_critic: Option<Arc<dyn CriticScorer>>` to `BenchmarkOptions` in `harness/crates/gorgon-agent/src/benchmark.rs`.
- Attach `#[serde(default, skip_serializing_if = "Option::is_none")] pub tts: Option<TtsTelemetry>` to `TaskExecutionResult` and aggregate `TtsTelemetry` token totals cleanly so `BenchmarkRunSummary` reflects true multi-candidate token consumption.
- Run live `N=1` vs `N=4` `gorgon benchmark --stage mvp` against `gorgon-serve --engine burn --device metal` on `0.1.0` weights and record results in `results/tts_s_star_010_n1.json`, `results/tts_s_star_010_n4.json`, `docs/benchmarks.md`, and `docs/feature-matrix.md`.

**Non-Goals:**
- Changing `TtsOrchestrator` selection semantics (already covered by `harness/crates/gorgon-agent/tests/tts_selection.rs`).
- Running on cloud CUDA hosts (`$0` local Apple Silicon Metal only).

## Decisions

1. **Per-candidate backend construction in `run_benchmark`:**
   - `run_benchmark` currently accepts `mut backend_factory: F` where `F: FnMut(&BenchmarkTask) -> Result<Box<dyn AgentModelBackend>, AgentError>`.
   - To keep `run_benchmark` backwards-compatible for existing callers (`stateful_parity.rs`, `chaos_100_trials.rs`) while supporting parallel `TtsOrchestrator::run_parallel`, we can either:
     - Run `TtsOrchestrator::run_stateful` when the backend supports snapshots, OR
     - Pre-build `N` backends from `backend_factory(task)` into a `Mutex<VecDeque<Box<dyn AgentModelBackend>>>` and hand them out inside `run_parallel`'s `Fn(usize) -> Result<Box<dyn AgentModelBackend>, AgentError>` closure!
   - **Chosen:** Pre-build `N` backends via `backend_factory(task)` into a `Mutex<VecDeque<...>>` for `run_parallel` (zero signature break for `run_benchmark` callers, works seamlessly with both `OpenAiBackend` / `gorgon-serve` and `ScriptedBackend` in unit tests!).
2. **Token accounting for `N > 1`:**
   - Use `tts_res.telemetry.total_prompt_tokens`, `total_completion_tokens`, and `total_tokens` in `TaskExecutionResult` so benchmark summaries report full multi-candidate compute cost alongside `tts: Some(tts_res.telemetry)`.

## Risks / Trade-offs
- **Risk:** `N=4` candidates × 3 tasks = 12 candidate runs on Apple Silicon Metal → **Mitigation:** At ~10.9s/task for `N=1` (single turn), `N=4` completes in ~2–3 minutes locally with `--tts-debug-rounds 0` or `2` and `--tts-timeout-secs 180`.
- **Risk:** `0.1.0` weights may achieve `0/3` pass@1 on both `N=1` and `N=4` → **Mitigation:** Record honest observed pass@1, token multiplier, and wall-clock latency cost verbatim as the `0.1.0` baseline for `0.3.0` comparison.

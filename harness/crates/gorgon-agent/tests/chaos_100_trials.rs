//! 100-consecutive-trial chaos and stability gate (`#429`).
//!
//! Executes 100 consecutive trials through `benchmark::run_benchmark` injecting:
//! - stream stalls (`StreamTimeout`),
//! - turn stall timeouts (`StallTimeout`),
//! - malformed `<tool_call>` payloads (`ToolCallParseFailure`),
//! - schema divergence (`ToolSchemaDivergence`),
//! - edit zero-match / multi-match failures (`EditMatchFailure`),
//! - read-before-write violations (`ReadBeforeWriteViolation`),
//! - periodic 2-step oscillation loops (`OscillationLoopDetected` + `SpinLoopTerminated`),
//! - sandbox command timeouts (`ToolTimeout`),
//! - backend HTTP 500 errors (`BackendHttpError`),
//! - and clean passing coding tasks.
//!
//! Asserts 100/100 clean terminal outcomes, zero panics, zero leaked sessions, and complete
//! structured failure telemetry in both `BenchmarkRunSummary` and JSONL transcripts.

use std::collections::BTreeMap;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use gorgon_agent::{
    run_benchmark, AgentError, AgentModelBackend, BenchmarkOptions, BenchmarkStage, BenchmarkTask,
    BoxFuture, FailureMode, GenerationOptions, ModelTurnOutput, PlanningPolicy, RunStatus,
    ScriptedBackend,
};
use gorgon_client::{ChatMessage, ClientError};
use gorgon_tools::{CommandExecutor, CommandOutput, CommandRequest, ToolError, WorkspaceRoot};
use tempfile::TempDir;

/// Tracks active sessions across all 100 chaos trials to prove zero session leaks.
struct SessionTrackingBackend {
    inner: ChaosMode,
    active_sessions: Arc<AtomicUsize>,
    closed: bool,
}

enum ChaosMode {
    Scripted(ScriptedBackend),
    StreamTimeout,
    TurnStall,
    BackendHttp500,
}

impl SessionTrackingBackend {
    fn new(inner: ChaosMode, active_sessions: Arc<AtomicUsize>) -> Self {
        active_sessions.fetch_add(1, Ordering::SeqCst);
        Self {
            inner,
            active_sessions,
            closed: false,
        }
    }
}

impl AgentModelBackend for SessionTrackingBackend {
    fn generate_turn<'a>(
        &'a mut self,
        messages: &'a [ChatMessage],
        delta_prompt: &'a str,
        opts: GenerationOptions,
    ) -> BoxFuture<'a, Result<ModelTurnOutput, AgentError>> {
        match &mut self.inner {
            ChaosMode::Scripted(s) => s.generate_turn(messages, delta_prompt, opts),
            ChaosMode::StreamTimeout => Box::pin(async {
                Err(AgentError::Client(ClientError::StreamTimeout(
                    "injected SSE idle timeout".to_string(),
                )))
            }),
            ChaosMode::TurnStall => Box::pin(async {
                tokio::time::sleep(Duration::from_secs(5)).await;
                unreachable!()
            }),
            ChaosMode::BackendHttp500 => Box::pin(async {
                Err(AgentError::Client(ClientError::ServerError {
                    status: 500,
                    code: "internal_error".to_string(),
                    message: "injected upstream 500".to_string(),
                }))
            }),
        }
    }

    fn snapshot<'a>(&'a mut self) -> BoxFuture<'a, Result<u64, AgentError>> {
        match &mut self.inner {
            ChaosMode::Scripted(s) => s.snapshot(),
            _ => Box::pin(async { Ok(0) }),
        }
    }

    fn rewind<'a>(&'a mut self, snapshot_id: u64) -> BoxFuture<'a, Result<(), AgentError>> {
        match &mut self.inner {
            ChaosMode::Scripted(s) => s.rewind(snapshot_id),
            _ => Box::pin(async { Ok(()) }),
        }
    }

    fn supports_rewind(&self) -> bool {
        matches!(self.inner, ChaosMode::Scripted(_))
    }

    fn backend_name(&self) -> &str {
        "chaos-tracker"
    }

    fn close<'a>(&'a mut self) -> BoxFuture<'a, Result<(), AgentError>> {
        if !self.closed {
            self.closed = true;
            self.active_sessions.fetch_sub(1, Ordering::SeqCst);
        }
        Box::pin(async { Ok(()) })
    }
}

/// Deterministic mock `CommandExecutor` that returns `SandboxTimeout` when invoked with `"hang"`.
struct ChaosCommandExecutor;

impl CommandExecutor for ChaosCommandExecutor {
    fn exec<'a>(
        &'a self,
        _workspace: &'a WorkspaceRoot,
        req: &'a CommandRequest,
    ) -> gorgon_tools::sandbox::BoxFuture<'a, Result<CommandOutput, ToolError>> {
        Box::pin(async move {
            if req.cmd.first().map(String::as_str) == Some("hang") {
                return Err(ToolError::SandboxTimeout(
                    "injected sandbox command timeout".to_string(),
                ));
            }
            Ok(CommandOutput {
                exit_code: 0,
                stdout: "ok\n".to_string(),
                stderr: String::new(),
                stdout_truncated: false,
                stderr_truncated: false,
                elapsed_ms: 1,
            })
        })
    }
}

fn make_chaos_tasks() -> Vec<BenchmarkTask> {
    (0..100usize)
        .map(|i| {
            let mut files = BTreeMap::new();
            files.insert("mod.rs".to_string(), "pub const V: i32 = 1;\n".to_string());
            let mut expected = BTreeMap::new();
            expected.insert("mod.rs".to_string(), "pub const V: i32 = 2;".to_string());
            BenchmarkTask {
                task_id: format!("chaos-{i:03}"),
                suite: "chaos".to_string(),
                name: format!("trial_{i:03}"),
                instruction: format!("Chaos trial {i}: update V to 2 in mod.rs"),
                files,
                expected_contains: expected,
                scripted_turns: Vec::new(),
            }
        })
        .collect()
}

#[tokio::test]
async fn hundred_consecutive_chaos_trials_terminate_cleanly_with_zero_leaks_and_full_telemetry() {
    let out_dir = TempDir::new().unwrap();
    let transcript_path = out_dir.path().join("chaos_100.jsonl");
    let summary_path = out_dir.path().join("chaos_100_summary.json");

    let active_sessions = Arc::new(AtomicUsize::new(0));
    let active_factory = Arc::clone(&active_sessions);

    let opts = BenchmarkOptions {
        stage: BenchmarkStage::Mvp,
        output_path: Some(summary_path.clone()),
        transcript_path: Some(transcript_path.clone()),
        max_turns: 12,
        planning_policy: PlanningPolicy::None,
        turn_timeout: Some(Duration::from_millis(60)),
        tool_timeout: Some(Duration::from_millis(60)),
        run_timeout: Some(Duration::from_secs(5)),
        command_executor: Some(Arc::new(ChaosCommandExecutor)),
        custom_tasks: Some(make_chaos_tasks()),
        ..Default::default()
    };

    let counter = Arc::new(AtomicUsize::new(0));
    let counter_factory = Arc::clone(&counter);

    let summary = run_benchmark(&opts, move |_task| {
        let idx = counter_factory.fetch_add(1, Ordering::SeqCst);
        let mode = match idx % 10 {
            // 0: StreamTimeout
            0 => ChaosMode::StreamTimeout,
            // 1: Turn stall exceeding turn_timeout -> StallTimeout
            1 => ChaosMode::TurnStall,
            // 2: Backend HTTP 500 error (must be isolated without aborting suite!)
            2 => ChaosMode::BackendHttp500,
            // 3: Malformed `<tool_call>` JSON followed by recovery and completion
            3 => ChaosMode::Scripted(ScriptedBackend::new(vec![
                r#"<tool_call>{broken json}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"read","arguments":{"path":"mod.rs"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"edit","arguments":{"path":"mod.rs","old_text":"1","new_text":"2"}}</tool_call>"#.to_string(),
                "Recovered after malformed tool call.".to_string(),
            ])),
            // 4: Schema divergence (missing new_text) followed by recovery
            4 => ChaosMode::Scripted(ScriptedBackend::new(vec![
                r#"<tool_call>{"name":"edit","arguments":{"path":"mod.rs","old_text":"1"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"read","arguments":{"path":"mod.rs"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"edit","arguments":{"path":"mod.rs","old_text":"1","new_text":"2"}}</tool_call>"#.to_string(),
                "Recovered after schema error.".to_string(),
            ])),
            // 5: Read-before-write + edit zero-match followed by recovery
            5 => ChaosMode::Scripted(ScriptedBackend::new(vec![
                r#"<tool_call>{"name":"edit","arguments":{"path":"mod.rs","old_text":"1","new_text":"2"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"read","arguments":{"path":"mod.rs"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"edit","arguments":{"path":"mod.rs","old_text":"NONEXISTENT","new_text":"2"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"edit","arguments":{"path":"mod.rs","old_text":"1","new_text":"2"}}</tool_call>"#.to_string(),
                "Recovered after safety + edit mismatch.".to_string(),
            ])),
            // 6: Periodic 2-cycle oscillation loop -> debounce redirect + early termination
            6 => ChaosMode::Scripted(ScriptedBackend::new(vec![
                r#"<tool_call>{"name":"read","arguments":{"path":"missing_a.rs"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"read","arguments":{"path":"missing_b.rs"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"read","arguments":{"path":"missing_a.rs"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"read","arguments":{"path":"missing_b.rs"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"read","arguments":{"path":"missing_a.rs"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"read","arguments":{"path":"missing_b.rs"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"read","arguments":{"path":"missing_a.rs"}}</tool_call>"#.to_string(),
            ])),
            // 7: Sandbox command timeout followed by clean completion
            7 => ChaosMode::Scripted(ScriptedBackend::new(vec![
                r#"<tool_call>{"name":"run_command","arguments":{"cmd":["hang"]}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"read","arguments":{"path":"mod.rs"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"edit","arguments":{"path":"mod.rs","old_text":"1","new_text":"2"}}</tool_call>"#.to_string(),
                "Recovered after command timeout.".to_string(),
            ])),
            // 8, 9: Clean passing trials
            _ => ChaosMode::Scripted(ScriptedBackend::new(vec![
                r#"<tool_call>{"name":"read","arguments":{"path":"mod.rs"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"edit","arguments":{"path":"mod.rs","old_text":"1","new_text":"2"}}</tool_call>"#.to_string(),
                "Done.".to_string(),
            ])),
        };
        Ok(Box::new(SessionTrackingBackend::new(
            mode,
            Arc::clone(&active_factory),
        )))
    })
    .await
    .unwrap();

    // 100/100 trials completed without panic or abort!
    assert_eq!(summary.total_tasks, 100);
    assert_eq!(summary.tasks.len(), 100);
    // 60 passing trials (buckets 3, 4, 5, 7, 8, 9 * 10 each)
    assert_eq!(summary.passed_tasks, 60);

    // Zero leaked sessions!
    assert_eq!(active_sessions.load(Ordering::SeqCst), 0);

    // Verify terminal status distribution.
    let timed_out = summary
        .tasks
        .iter()
        .filter(|t| t.status == RunStatus::TimedOut)
        .count();
    assert_eq!(timed_out, 20); // 10 StreamTimeout + 10 TurnStall

    let breaker_terminated = summary
        .tasks
        .iter()
        .filter(|t| t.status == RunStatus::CircuitBreakerTerminated)
        .count();
    assert_eq!(breaker_terminated, 10); // 10 oscillation loops

    // Verify exact failure-mode telemetry counts across all 100 trials.
    let fc = &summary.failure_counts;
    assert_eq!(fc.count(FailureMode::StreamTimeout), 10);
    assert_eq!(fc.count(FailureMode::StallTimeout), 10);
    assert_eq!(fc.count(FailureMode::BackendHttpError), 10);
    assert_eq!(fc.count(FailureMode::ToolCallParseFailure), 10);
    assert_eq!(fc.count(FailureMode::ToolSchemaDivergence), 10);
    assert_eq!(fc.count(FailureMode::ReadBeforeWriteViolation), 10);
    assert_eq!(fc.count(FailureMode::EditMatchFailure), 10);
    assert_eq!(fc.count(FailureMode::ToolTimeout), 10);
    assert!(fc.count(FailureMode::OscillationLoopDetected) >= 10);
    assert_eq!(fc.count(FailureMode::SpinLoopTerminated), 10);

    // Verify JSONL transcript has 100 valid lines.
    let raw_jsonl = fs::read_to_string(&transcript_path).unwrap();
    let lines: Vec<&str> = raw_jsonl.lines().collect();
    assert_eq!(lines.len(), 100);
    for line in lines {
        let parsed: serde_json::Value = serde_json::from_str(line).unwrap();
        assert!(parsed.get("task_id").is_some());
        assert!(parsed.get("failure_counts").is_some());
    }

    // Verify JSON summary file was written.
    let raw_summary = fs::read_to_string(&summary_path).unwrap();
    let parsed_summary: serde_json::Value = serde_json::from_str(&raw_summary).unwrap();
    assert_eq!(parsed_summary["total_tasks"], 100);
}

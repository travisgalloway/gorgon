//! Integration tests for `S*` execution-grounded test-time selection (`#553`).

use std::convert::Infallible;
use std::fs;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use gorgon_agent::{
    AgentConfig, AgentError, AgentModelBackend, BoxFuture, GenerationOptions, HttpCriticScorer,
    ModelTurnOutput, PlanningPolicy, RunStatus, ScriptedBackend, TtsConfig, TtsOrchestrator,
};
use gorgon_client::ChatMessage;
use gorgon_tools::{CommandExecutor, CommandOutput, CommandRequest, ToolError, WorkspaceRoot};
use http::{Request, Response, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::net::TcpListener;

/// Pure-Rust cross-platform `CommandExecutor` that evaluates workspace `solution.py`
/// directly without depending on host Python/shell binaries.
struct SolutionCheckExecutor;

impl CommandExecutor for SolutionCheckExecutor {
    fn exec<'a>(
        &'a self,
        workspace: &'a WorkspaceRoot,
        req: &'a CommandRequest,
    ) -> gorgon_tools::sandbox::BoxFuture<'a, Result<CommandOutput, ToolError>> {
        Box::pin(async move {
            let content =
                fs::read_to_string(workspace.root().join("solution.py")).unwrap_or_default();
            let mode = req.cmd.first().map(String::as_str).unwrap_or("public");
            match mode {
                "public" => {
                    // Passes for both "general_fix" and "shortcut_fix", fails for "broken".
                    let ok = content.contains("general_fix") || content.contains("shortcut_fix");
                    Ok(CommandOutput {
                        exit_code: if ok { 0 } else { 1 },
                        stdout: if ok {
                            "public tests passed\n".into()
                        } else {
                            String::new()
                        },
                        stderr: if ok {
                            String::new()
                        } else {
                            "AssertionError: expected general_fix or shortcut_fix\n".into()
                        },
                        stdout_truncated: false,
                        stderr_truncated: false,
                        elapsed_ms: 1,
                    })
                }
                "distinguish_edge" => {
                    // Only passes for "general_fix", fails for "shortcut_fix"!
                    let ok = content.contains("general_fix");
                    Ok(CommandOutput {
                        exit_code: if ok { 0 } else { 1 },
                        stdout: if ok {
                            "edge case passed\n".into()
                        } else {
                            String::new()
                        },
                        stderr: if ok {
                            String::new()
                        } else {
                            "AssertionError: shortcut failed edge case\n".into()
                        },
                        stdout_truncated: false,
                        stderr_truncated: false,
                        elapsed_ms: 1,
                    })
                }
                _ => Ok(CommandOutput {
                    exit_code: 0,
                    stdout: "ok\n".into(),
                    stderr: String::new(),
                    stdout_truncated: false,
                    stderr_truncated: false,
                    elapsed_ms: 1,
                }),
            }
        })
    }
}

#[tokio::test]
async fn single_shot_passthrough_n_equals_1_preserves_standard_runtime() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("solution.py"), "return broken\n").unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();

    let orchestrator = TtsOrchestrator::new(
        AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            ..Default::default()
        },
        TtsConfig::default(), // candidates == 1
        Some(Arc::new(SolutionCheckExecutor)),
        None,
    )
    .unwrap();

    let res = orchestrator
        .run_parallel("Fix solution.py", ws, |_idx| {
            Ok(Box::new(ScriptedBackend::new(vec![
                r#"<tool_call>{"name":"read","arguments":{"path":"solution.py"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"edit","arguments":{"path":"solution.py","old_text":"broken","new_text":"general_fix"}}</tool_call>"#.to_string(),
                "Fixed single-shot.".to_string(),
            ])))
        })
        .await
        .unwrap();

    assert_eq!(res.telemetry.candidate_count, 1);
    assert_eq!(res.telemetry.selected_candidate_index, 0);
    assert_eq!(res.selected_run.status, RunStatus::Completed);
    assert!(fs::read_to_string(dir.path().join("solution.py"))
        .unwrap()
        .contains("general_fix"));
}

#[tokio::test]
async fn parallel_n4_isolated_candidates_with_iterative_debug_and_jsonl_telemetry() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("solution.py"), "return broken\n").unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();
    let log_dir = TempDir::new().unwrap();
    let jsonl_path = log_dir.path().join("tts_telemetry.jsonl");

    let tts_cfg = TtsConfig {
        candidates: 4,
        max_debug_rounds: 2,
        public_test_cmd: vec!["public".to_string()],
        transcript_path: Some(jsonl_path.clone()),
        ..Default::default()
    };

    let orchestrator = TtsOrchestrator::new(
        AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            ..Default::default()
        },
        tts_cfg,
        Some(Arc::new(SolutionCheckExecutor)),
        None,
    )
    .unwrap();

    // Candidate 0: broken (stays broken across all 2 debug rounds)
    // Candidate 1: broken on round 0 -> repairs to general_fix on debug round 1!
    // Candidate 2: broken on all rounds (also creates a junk file that must NOT pollute target workspace!)
    // Candidate 3: broken on all rounds
    let res = orchestrator
        .run_parallel("Fix solution.py", ws, |idx| {
            let script = match idx {
                1 => vec![
                    // Round 0: leaves broken
                    "Initial broken attempt.".to_string(),
                    // Debug round 1: reads and fixes to general_fix!
                    r#"<tool_call>{"name":"read","arguments":{"path":"solution.py"}}</tool_call>"#.to_string(),
                    r#"<tool_call>{"name":"edit","arguments":{"path":"solution.py","old_text":"broken","new_text":"general_fix"}}</tool_call>"#.to_string(),
                    "Repaired in debug round 1.".to_string(),
                ],
                2 => vec![
                    r#"<tool_call>{"name":"write","arguments":{"path":"junk_from_loser.txt","content":"should_not_appear"}}</tool_call>"#.to_string(),
                    "Still broken.".to_string(),
                    "Still broken r1.".to_string(),
                    "Still broken r2.".to_string(),
                ],
                _ => vec![
                    "Broken r0.".to_string(),
                    "Broken r1.".to_string(),
                    "Broken r2.".to_string(),
                ],
            };
            Ok(Box::new(ScriptedBackend::new(script)))
        })
        .await
        .unwrap();

    assert_eq!(res.telemetry.candidate_count, 4);
    assert_eq!(res.telemetry.selected_candidate_index, 1);
    assert_eq!(res.telemetry.survivor_indices, vec![1]);
    assert_eq!(res.telemetry.candidates[1].debug_rounds, 1);
    assert!(res.telemetry.candidates[1].public_passed);
    // Failing candidates stop strictly at max_debug_rounds = 2.
    assert_eq!(res.telemetry.candidates[0].debug_rounds, 2);
    assert!(!res.telemetry.candidates[0].public_passed);
    assert!(res.telemetry.prefix_reused);
    assert!(res.telemetry.critic_fallback_used);

    // Target workspace received ONLY winning candidate's patch (zero junk from loser!).
    assert!(fs::read_to_string(dir.path().join("solution.py"))
        .unwrap()
        .contains("general_fix"));
    assert!(!dir.path().join("junk_from_loser.txt").exists());
    assert_eq!(res.applied_files, vec!["solution.py"]);

    // Structured JSONL telemetry written cleanly.
    let raw_jsonl = fs::read_to_string(&jsonl_path).unwrap();
    let parsed: Value = serde_json::from_str(raw_jsonl.trim()).unwrap();
    assert_eq!(parsed["candidate_count"], 4);
    assert_eq!(parsed["selected_candidate_index"], 1);
}

#[tokio::test]
async fn pairwise_distinguishing_test_matrix_separates_shortcut_from_general_fix() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("solution.py"), "return broken\n").unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();

    let tts_cfg = TtsConfig {
        candidates: 2,
        max_debug_rounds: 1,
        max_distinguishing_tests: 2,
        public_test_cmd: vec!["public".to_string()],
        ..Default::default()
    };

    let orchestrator = TtsOrchestrator::new(
        AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            ..Default::default()
        },
        tts_cfg,
        Some(Arc::new(SolutionCheckExecutor)),
        None,
    )
    .unwrap();

    // Candidate 0: shortcut_fix (passes public, fails distinguish_edge)
    // Candidate 1: general_fix (passes public AND passes distinguish_edge)
    // usize::MAX: synthesizer returns JSON distinguishing test `distinguish_edge`
    let res = orchestrator
        .run_parallel("Fix solution.py", ws, |idx| {
            let script = match idx {
                0 => vec![
                    r#"<tool_call>{"name":"read","arguments":{"path":"solution.py"}}</tool_call>"#.to_string(),
                    r#"<tool_call>{"name":"edit","arguments":{"path":"solution.py","old_text":"broken","new_text":"shortcut_fix"}}</tool_call>"#.to_string(),
                    "Shortcut fix.".to_string(),
                ],
                1 => vec![
                    r#"<tool_call>{"name":"read","arguments":{"path":"solution.py"}}</tool_call>"#.to_string(),
                    r#"<tool_call>{"name":"edit","arguments":{"path":"solution.py","old_text":"broken","new_text":"general_fix"}}</tool_call>"#.to_string(),
                    "General fix.".to_string(),
                ],
                _ => vec![json!({
                    "distinguishing_tests": [
                        {"name": "edge_case_1", "cmd": ["distinguish_edge"]}
                    ]
                })
                .to_string()],
            };
            Ok(Box::new(ScriptedBackend::new(script)))
        })
        .await
        .unwrap();

    assert_eq!(res.telemetry.survivor_indices, vec![0, 1]);
    assert_eq!(res.telemetry.distinguishing_test_names, vec!["edge_case_1"]);
    assert_eq!(
        res.telemetry.distinguishing_pass_matrix,
        vec![vec![false], vec![true]]
    );
    assert_eq!(res.telemetry.selected_candidate_index, 1);
    assert!(fs::read_to_string(dir.path().join("solution.py"))
        .unwrap()
        .contains("general_fix"));
}

#[tokio::test]
async fn model_11_http_critic_breaks_ties_and_falls_back_gracefully_when_unavailable() {
    // Spawn a mock MODEL-11 HTTP critic returning 0.62 for candidate 0 and 0.91 for candidate 1.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let _ = http1::Builder::new()
                    .serve_connection(
                        TokioIo::new(stream),
                        service_fn(|req: Request<Incoming>| async move {
                            let body = req
                                .into_body()
                                .collect()
                                .await
                                .map(|b| b.to_bytes())
                                .unwrap_or_default();
                            let val: Value =
                                serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
                            let cand_idx = val["candidate_index"].as_u64().unwrap_or(0);
                            let score = if cand_idx == 1 { 0.91 } else { 0.62 };
                            Ok::<_, Infallible>(
                                Response::builder()
                                    .status(StatusCode::OK)
                                    .header("content-type", "application/json")
                                    .body(Full::new(Bytes::from(
                                        json!({"score": score}).to_string(),
                                    )))
                                    .unwrap(),
                            )
                        }),
                    )
                    .await;
            });
        }
    });

    // 1. Live critic tie-break: both candidates pass public + distinguishing tests; critic picks Candidate 1 (0.91 > 0.62).
    let dir1 = TempDir::new().unwrap();
    fs::write(dir1.path().join("solution.py"), "return broken\n").unwrap();
    let ws1 = WorkspaceRoot::new(dir1.path()).unwrap();

    let critic = HttpCriticScorer::new(format!("http://{addr}"), Duration::from_secs(2)).unwrap();
    let orch = TtsOrchestrator::new(
        AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            ..Default::default()
        },
        TtsConfig {
            candidates: 2,
            max_debug_rounds: 0,
            max_distinguishing_tests: 0,
            public_test_cmd: vec!["public".to_string()],
            ..Default::default()
        },
        Some(Arc::new(SolutionCheckExecutor)),
        Some(Arc::new(critic)),
    )
    .unwrap();

    let res = orch
        .run_parallel("Fix solution.py", ws1, |idx| {
            let repl = if idx == 0 {
                "general_fix # a"
            } else {
                "general_fix # b_longer_diff"
            };
            Ok(Box::new(ScriptedBackend::new(vec![
                r#"<tool_call>{"name":"read","arguments":{"path":"solution.py"}}</tool_call>"#.to_string(),
                format!(
                    r#"<tool_call>{{"name":"edit","arguments":{{"path":"solution.py","old_text":"broken","new_text":"{repl}"}}}}</tool_call>"#
                ),
                "Done.".to_string(),
            ])))
        })
        .await
        .unwrap();

    assert!(!res.telemetry.critic_fallback_used);
    assert_eq!(res.telemetry.critic_scores, vec![Some(0.62), Some(0.91)]);
    assert_eq!(res.telemetry.selected_candidate_index, 1);

    server.abort();

    // 2. Unavailable critic (port closed / aborted) -> graceful fallback with critic_fallback_used = true!
    let dir2 = TempDir::new().unwrap();
    fs::write(dir2.path().join("solution.py"), "return broken\n").unwrap();
    let ws2 = WorkspaceRoot::new(dir2.path()).unwrap();
    let dead_critic =
        HttpCriticScorer::new(format!("http://{addr}"), Duration::from_millis(150)).unwrap();
    let orch_fallback = TtsOrchestrator::new(
        AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            ..Default::default()
        },
        TtsConfig {
            candidates: 2,
            max_debug_rounds: 0,
            max_distinguishing_tests: 0,
            public_test_cmd: vec!["public".to_string()],
            ..Default::default()
        },
        Some(Arc::new(SolutionCheckExecutor)),
        Some(Arc::new(dead_critic)),
    )
    .unwrap();

    let res_fb = orch_fallback
        .run_parallel("Fix solution.py", ws2, |idx| {
            let repl = if idx == 0 {
                "general_fix # a"
            } else {
                "general_fix # b_longer_diff"
            };
            Ok(Box::new(ScriptedBackend::new(vec![
                r#"<tool_call>{"name":"read","arguments":{"path":"solution.py"}}</tool_call>"#.to_string(),
                format!(
                    r#"<tool_call>{{"name":"edit","arguments":{{"path":"solution.py","old_text":"broken","new_text":"{repl}"}}}}</tool_call>"#
                ),
                "Done.".to_string(),
            ])))
        })
        .await
        .unwrap();

    assert!(res_fb.telemetry.critic_fallback_used);
    // Without critic, smaller clean diff (candidate 0) wins tie deterministically!
    assert_eq!(res_fb.telemetry.selected_candidate_index, 0);
}

#[tokio::test]
async fn stateful_tts_reuses_snapshot_rewind_and_enforces_caps_and_task_timeout() {
    // 1. Cap rejection before execution.
    let bad = TtsOrchestrator::new(
        AgentConfig::default(),
        TtsConfig {
            candidates: 12,
            ..Default::default()
        },
        None,
        None,
    );
    assert!(matches!(bad, Err(AgentError::InvalidConfig(_))));

    // 2. Stateful snapshot/rewind reuse across N=2 branches.
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("solution.py"), "return broken\n").unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();
    let mut scripted = ScriptedBackend::new(vec![
        r#"<tool_call>{"name":"read","arguments":{"path":"solution.py"}}</tool_call>"#.to_string(),
        r#"<tool_call>{"name":"edit","arguments":{"path":"solution.py","old_text":"broken","new_text":"general_fix"}}</tool_call>"#.to_string(),
        "Fixed.".to_string(),
    ]);
    let orch = TtsOrchestrator::new(
        AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            ..Default::default()
        },
        TtsConfig {
            candidates: 2,
            max_debug_rounds: 0,
            max_distinguishing_tests: 0,
            public_test_cmd: vec!["public".to_string()],
            ..Default::default()
        },
        Some(Arc::new(SolutionCheckExecutor)),
        None,
    )
    .unwrap();
    let stateful_res = orch
        .run_stateful("Fix solution.py", ws, &mut scripted)
        .await
        .unwrap();
    assert!(stateful_res.telemetry.prefix_reused);
    assert_eq!(scripted.rewind_events().len(), 2);

    // 3. Per-task timeout terminates cleanly without hanging.
    struct SlowBackend;
    impl AgentModelBackend for SlowBackend {
        fn generate_turn<'a>(
            &'a mut self,
            _messages: &'a [ChatMessage],
            _delta_prompt: &'a str,
            _opts: GenerationOptions,
        ) -> BoxFuture<'a, Result<ModelTurnOutput, AgentError>> {
            Box::pin(async {
                tokio::time::sleep(Duration::from_secs(5)).await;
                unreachable!()
            })
        }
        fn snapshot<'a>(&'a mut self) -> BoxFuture<'a, Result<u64, AgentError>> {
            Box::pin(async { Ok(0) })
        }
        fn rewind<'a>(&'a mut self, _id: u64) -> BoxFuture<'a, Result<(), AgentError>> {
            Box::pin(async { Ok(()) })
        }
        fn supports_rewind(&self) -> bool {
            false
        }
        fn backend_name(&self) -> &str {
            "slow"
        }
    }

    let dir_t = TempDir::new().unwrap();
    fs::write(dir_t.path().join("solution.py"), "return broken\n").unwrap();
    let ws_t = WorkspaceRoot::new(dir_t.path()).unwrap();
    let orch_timeout = TtsOrchestrator::new(
        AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            ..Default::default()
        },
        TtsConfig {
            candidates: 2,
            max_debug_rounds: 1,
            per_task_timeout: Duration::from_millis(90),
            ..Default::default()
        },
        Some(Arc::new(SolutionCheckExecutor)),
        None,
    )
    .unwrap();
    let t_res = orch_timeout
        .run_parallel("Slow task", ws_t, |_| Ok(Box::new(SlowBackend)))
        .await
        .unwrap();
    assert!(t_res.telemetry.timed_out);
    assert_eq!(t_res.selected_run.status, RunStatus::TimedOut);
}

#[tokio::test]
async fn critic_nan_and_timeout_trigger_deterministic_fallback() {
    use gorgon_agent::{CriticRequest, CriticScorer};

    struct NanCritic;
    impl CriticScorer for NanCritic {
        fn score<'a>(
            &'a self,
            req: &'a CriticRequest,
        ) -> BoxFuture<'a, Result<Option<f64>, AgentError>> {
            let val = if req.candidate_index == 1 {
                f64::NAN
            } else {
                0.85
            };
            Box::pin(async move { Ok(Some(val)) })
        }
    }

    struct HangingCritic;
    impl CriticScorer for HangingCritic {
        fn score<'a>(
            &'a self,
            _req: &'a CriticRequest,
        ) -> BoxFuture<'a, Result<Option<f64>, AgentError>> {
            Box::pin(async {
                tokio::time::sleep(Duration::from_secs(5)).await;
                Ok(Some(0.99))
            })
        }
    }

    // 1. NaN score on candidate 1 (larger diff) must NOT beat candidate 0 (smaller diff) via total_cmp!
    let dir1 = TempDir::new().unwrap();
    fs::write(dir1.path().join("solution.py"), "return broken\n").unwrap();
    let ws1 = WorkspaceRoot::new(dir1.path()).unwrap();
    let orch_nan = TtsOrchestrator::new(
        AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            ..Default::default()
        },
        TtsConfig {
            candidates: 2,
            max_debug_rounds: 0,
            max_distinguishing_tests: 0,
            public_test_cmd: vec!["public".to_string()],
            ..Default::default()
        },
        Some(Arc::new(SolutionCheckExecutor)),
        Some(Arc::new(NanCritic)),
    )
    .unwrap();
    let res_nan = orch_nan
        .run_parallel("Fix solution.py", ws1, |idx| {
            let repl = if idx == 0 {
                "general_fix # short"
            } else {
                "general_fix # much_longer_patch_with_nan_score"
            };
            Ok(Box::new(ScriptedBackend::new(vec![
                r#"<tool_call>{"name":"read","arguments":{"path":"solution.py"}}</tool_call>"#.to_string(),
                format!(
                    r#"<tool_call>{{"name":"edit","arguments":{{"path":"solution.py","old_text":"broken","new_text":"{repl}"}}}}</tool_call>"#
                ),
                "Done.".to_string(),
            ])))
        })
        .await
        .unwrap();
    assert!(res_nan.telemetry.critic_fallback_used);
    assert_eq!(res_nan.telemetry.critic_scores, vec![Some(0.85), None]);
    assert_eq!(res_nan.telemetry.selected_candidate_index, 0);

    // 2. Hanging custom critic triggers critic_timeout fallback without stalling.
    let dir2 = TempDir::new().unwrap();
    fs::write(dir2.path().join("solution.py"), "return broken\n").unwrap();
    let ws2 = WorkspaceRoot::new(dir2.path()).unwrap();
    let orch_hang = TtsOrchestrator::new(
        AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            ..Default::default()
        },
        TtsConfig {
            candidates: 2,
            max_debug_rounds: 0,
            max_distinguishing_tests: 0,
            public_test_cmd: vec!["public".to_string()],
            critic_timeout: Duration::from_millis(80),
            ..Default::default()
        },
        Some(Arc::new(SolutionCheckExecutor)),
        Some(Arc::new(HangingCritic)),
    )
    .unwrap();
    let started = std::time::Instant::now();
    let res_hang = orch_hang
        .run_parallel("Fix solution.py", ws2, |idx| {
            let repl = if idx == 0 {
                "general_fix # a"
            } else {
                "general_fix # b_longer"
            };
            Ok(Box::new(ScriptedBackend::new(vec![
                r#"<tool_call>{"name":"read","arguments":{"path":"solution.py"}}</tool_call>"#.to_string(),
                format!(
                    r#"<tool_call>{{"name":"edit","arguments":{{"path":"solution.py","old_text":"broken","new_text":"{repl}"}}}}</tool_call>"#
                ),
                "Done.".to_string(),
            ])))
        })
        .await
        .unwrap();
    assert!(started.elapsed() < Duration::from_secs(2));
    assert!(res_hang.telemetry.critic_fallback_used);
    assert_eq!(res_hang.telemetry.selected_candidate_index, 0);
}

#[tokio::test]
async fn all_failing_candidates_leave_target_workspace_unmodified() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("solution.py"), "return broken\n").unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();

    let orch = TtsOrchestrator::new(
        AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            ..Default::default()
        },
        TtsConfig {
            candidates: 2,
            max_debug_rounds: 0,
            max_distinguishing_tests: 0,
            public_test_cmd: vec!["public".to_string()],
            ..Default::default()
        },
        Some(Arc::new(SolutionCheckExecutor)),
        None,
    )
    .unwrap();

    // Both candidates modify solution.py, but neither satisfies the public test.
    let res = orch
        .run_parallel("Fix solution.py", ws, |idx| {
            let text = format!("still_bad_{idx}");
            Ok(Box::new(ScriptedBackend::new(vec![
                r#"<tool_call>{"name":"read","arguments":{"path":"solution.py"}}</tool_call>"#.to_string(),
                format!(
                    r#"<tool_call>{{"name":"edit","arguments":{{"path":"solution.py","old_text":"broken","new_text":"{text}"}}}}</tool_call>"#
                ),
                "Attempted fix.".to_string(),
            ])))
        })
        .await
        .unwrap();

    assert!(res.telemetry.survivor_indices.is_empty());
    assert!(res.applied_files.is_empty());
    assert_eq!(
        fs::read_to_string(dir.path().join("solution.py")).unwrap(),
        "return broken\n"
    );
}

#[tokio::test]
async fn stateful_tts_timeout_on_first_candidate_preserves_shared_session_for_second() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct TimeoutThenSucceedStatefulBackend {
        closed: Arc<AtomicBool>,
        rewinds: Arc<AtomicUsize>,
        call_idx: usize,
    }

    impl AgentModelBackend for TimeoutThenSucceedStatefulBackend {
        fn generate_turn<'a>(
            &'a mut self,
            _messages: &'a [ChatMessage],
            _delta_prompt: &'a str,
            _opts: GenerationOptions,
        ) -> BoxFuture<'a, Result<ModelTurnOutput, AgentError>> {
            let is_closed = self.closed.load(Ordering::SeqCst);
            let idx = self.call_idx;
            self.call_idx += 1;
            Box::pin(async move {
                if is_closed {
                    return Err(AgentError::Benchmark("session was closed".to_string()));
                }
                match idx {
                    // Candidate 0 stalls past turn_timeout.
                    0 => {
                        tokio::time::sleep(Duration::from_secs(2)).await;
                        unreachable!()
                    }
                    // Candidate 1 reads, edits to general_fix, and finishes.
                    1 => Ok(ModelTurnOutput {
                        raw_text: r#"<tool_call>{"name":"read","arguments":{"path":"solution.py"}}</tool_call>"#.to_string(),
                        plain_text: String::new(),
                        tool_calls: vec![gorgon_client::ToolCall {
                            name: "read".to_string(),
                            arguments: json!({"path": "solution.py"}),
                        }],
                        prompt_tokens: 10,
                        completion_tokens: 5,
                        finish_reason: Some("tool_calls".to_string()),
                    }),
                    2 => Ok(ModelTurnOutput {
                        raw_text: r#"<tool_call>{"name":"edit","arguments":{"path":"solution.py","old_text":"broken","new_text":"general_fix"}}</tool_call>"#.to_string(),
                        plain_text: String::new(),
                        tool_calls: vec![gorgon_client::ToolCall {
                            name: "edit".to_string(),
                            arguments: json!({
                                "path": "solution.py",
                                "old_text": "broken",
                                "new_text": "general_fix"
                            }),
                        }],
                        prompt_tokens: 10,
                        completion_tokens: 5,
                        finish_reason: Some("tool_calls".to_string()),
                    }),
                    _ => Ok(ModelTurnOutput {
                        raw_text: "Fixed on candidate 1.".to_string(),
                        plain_text: "Fixed on candidate 1.".to_string(),
                        tool_calls: Vec::new(),
                        prompt_tokens: 10,
                        completion_tokens: 5,
                        finish_reason: Some("stop".to_string()),
                    }),
                }
            })
        }

        fn snapshot<'a>(&'a mut self) -> BoxFuture<'a, Result<u64, AgentError>> {
            let is_closed = self.closed.load(Ordering::SeqCst);
            Box::pin(async move {
                if is_closed {
                    return Err(AgentError::Benchmark("session was closed".to_string()));
                }
                Ok(42)
            })
        }

        fn rewind<'a>(&'a mut self, _id: u64) -> BoxFuture<'a, Result<(), AgentError>> {
            let is_closed = self.closed.load(Ordering::SeqCst);
            let rewinds = Arc::clone(&self.rewinds);
            Box::pin(async move {
                if is_closed {
                    return Err(AgentError::Benchmark(
                        "cannot rewind closed session".to_string(),
                    ));
                }
                rewinds.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
        }

        fn supports_rewind(&self) -> bool {
            true
        }

        fn backend_name(&self) -> &str {
            "shared-stateful"
        }

        fn close<'a>(&'a mut self) -> BoxFuture<'a, Result<(), AgentError>> {
            self.closed.store(true, Ordering::SeqCst);
            Box::pin(async { Ok(()) })
        }
    }

    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("solution.py"), "return broken\n").unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();

    let closed = Arc::new(AtomicBool::new(false));
    let rewinds = Arc::new(AtomicUsize::new(0));
    let mut backend = TimeoutThenSucceedStatefulBackend {
        closed: Arc::clone(&closed),
        rewinds: Arc::clone(&rewinds),
        call_idx: 0,
    };

    let orch = TtsOrchestrator::new(
        AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            turn_timeout: Some(Duration::from_millis(80)),
            ..Default::default()
        },
        TtsConfig {
            candidates: 2,
            max_debug_rounds: 0,
            max_distinguishing_tests: 0,
            public_test_cmd: vec!["public".to_string()],
            per_task_timeout: Duration::from_secs(5),
            ..Default::default()
        },
        Some(Arc::new(SolutionCheckExecutor)),
        None,
    )
    .unwrap();

    let res = orch
        .run_stateful("Fix solution.py", ws, &mut backend)
        .await
        .unwrap();

    assert!(
        !closed.load(Ordering::SeqCst),
        "shared stateful session must not be closed on candidate 0 timeout"
    );
    assert_eq!(rewinds.load(Ordering::SeqCst), 2);
    assert_eq!(res.telemetry.candidates[0].status, RunStatus::TimedOut);
    assert!(!res.telemetry.candidates[0].public_passed);
    assert!(res.telemetry.candidates[1].public_passed);
    assert_eq!(res.telemetry.selected_candidate_index, 1);
    assert!(fs::read_to_string(dir.path().join("solution.py"))
        .unwrap()
        .contains("general_fix"));
}

#[tokio::test]
async fn parallel_tts_isolates_single_candidate_error_and_fails_if_all_error() {
    struct FailingBackend;
    impl AgentModelBackend for FailingBackend {
        fn generate_turn<'a>(
            &'a mut self,
            _messages: &'a [ChatMessage],
            _delta_prompt: &'a str,
            _opts: GenerationOptions,
        ) -> BoxFuture<'a, Result<ModelTurnOutput, AgentError>> {
            Box::pin(async { Err(AgentError::Benchmark("transient HTTP 500".to_string())) })
        }
        fn snapshot<'a>(&'a mut self) -> BoxFuture<'a, Result<u64, AgentError>> {
            Box::pin(async { Ok(0) })
        }
        fn rewind<'a>(&'a mut self, _id: u64) -> BoxFuture<'a, Result<(), AgentError>> {
            Box::pin(async { Ok(()) })
        }
        fn supports_rewind(&self) -> bool {
            false
        }
        fn backend_name(&self) -> &str {
            "failing"
        }
    }

    // 1. Candidate 0 errors while Candidate 1 succeeds -> Candidate 1 is selected and applied.
    let dir1 = TempDir::new().unwrap();
    fs::write(dir1.path().join("solution.py"), "return broken\n").unwrap();
    let ws1 = WorkspaceRoot::new(dir1.path()).unwrap();

    let orch = TtsOrchestrator::new(
        AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            ..Default::default()
        },
        TtsConfig {
            candidates: 2,
            max_debug_rounds: 0,
            max_distinguishing_tests: 0,
            public_test_cmd: vec!["public".to_string()],
            ..Default::default()
        },
        Some(Arc::new(SolutionCheckExecutor)),
        None,
    )
    .unwrap();

    let res = orch
        .run_parallel("Fix solution.py", ws1, |idx| {
            if idx == 0 {
                Ok(Box::new(FailingBackend))
            } else {
                Ok(Box::new(ScriptedBackend::new(vec![
                    r#"<tool_call>{"name":"read","arguments":{"path":"solution.py"}}</tool_call>"#.to_string(),
                    r#"<tool_call>{"name":"edit","arguments":{"path":"solution.py","old_text":"broken","new_text":"general_fix"}}</tool_call>"#.to_string(),
                    "Fixed.".to_string(),
                ])))
            }
        })
        .await
        .unwrap();

    assert_eq!(res.telemetry.selected_candidate_index, 1);
    assert!(!res.telemetry.candidates[0].public_passed);
    assert!(res.telemetry.candidates[1].public_passed);
    assert!(fs::read_to_string(dir1.path().join("solution.py"))
        .unwrap()
        .contains("general_fix"));

    // 2. All candidates error -> returns Err.
    let dir2 = TempDir::new().unwrap();
    fs::write(dir2.path().join("solution.py"), "return broken\n").unwrap();
    let ws2 = WorkspaceRoot::new(dir2.path()).unwrap();
    let err = orch
        .run_parallel("Fix solution.py", ws2, |_| Ok(Box::new(FailingBackend)))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("transient HTTP 500"));
}

#[tokio::test]
async fn adaptive_tts_fast_path_accepts_passing_candidate_zero_without_escalation() {
    use gorgon_agent::{CriticRequest, CriticScorer};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingCritic(Arc<AtomicUsize>);
    impl CriticScorer for CountingCritic {
        fn score<'a>(
            &'a self,
            _req: &'a CriticRequest,
        ) -> BoxFuture<'a, Result<Option<f64>, AgentError>> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Ok(Some(0.9)) })
        }
    }

    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("solution.py"), "return broken\n").unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();
    let log_dir = TempDir::new().unwrap();
    let jsonl_path = log_dir.path().join("adaptive_fast.jsonl");

    let backend_calls = Arc::new(AtomicUsize::new(0));
    let critic_calls = Arc::new(AtomicUsize::new(0));

    let orch = TtsOrchestrator::new(
        AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            ..Default::default()
        },
        TtsConfig {
            candidates: 4,
            max_debug_rounds: 2,
            public_test_cmd: vec!["public".to_string()],
            transcript_path: Some(jsonl_path.clone()),
            adaptive_escalate: true,
            ..Default::default()
        },
        Some(Arc::new(SolutionCheckExecutor)),
        Some(Arc::new(CountingCritic(Arc::clone(&critic_calls)))),
    )
    .unwrap();

    let calls_ref = Arc::clone(&backend_calls);
    let res = orch
        .run_parallel("Fix solution.py", ws, move |idx| {
            calls_ref.fetch_add(1, Ordering::SeqCst);
            assert_eq!(idx, 0, "adaptive fast-path must not spawn candidates 1..N");
            Ok(Box::new(ScriptedBackend::new(vec![
                r#"<tool_call>{"name":"read","arguments":{"path":"solution.py"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"edit","arguments":{"path":"solution.py","old_text":"broken","new_text":"general_fix"}}</tool_call>"#.to_string(),
                "Fixed cleanly on candidate 0.".to_string(),
            ])))
        })
        .await
        .unwrap();

    assert_eq!(res.telemetry.candidate_count, 4);
    assert!(!res.telemetry.escalated);
    assert_eq!(res.telemetry.candidates_executed, 1);
    assert_eq!(res.telemetry.debug_rounds_used, 0);
    assert_eq!(res.telemetry.selected_candidate_index, 0);
    assert_eq!(backend_calls.load(Ordering::SeqCst), 1);
    assert_eq!(critic_calls.load(Ordering::SeqCst), 0);
    assert_eq!(res.applied_files, vec!["solution.py"]);
    assert!(fs::read_to_string(dir.path().join("solution.py"))
        .unwrap()
        .contains("general_fix"));

    let raw_jsonl = fs::read_to_string(&jsonl_path).unwrap();
    let parsed: Value = serde_json::from_str(raw_jsonl.trim()).unwrap();
    assert_eq!(parsed["escalated"], false);
    assert_eq!(parsed["candidates_executed"], 1);
    assert_eq!(parsed["debug_rounds_used"], 0);
}

#[tokio::test]
async fn adaptive_tts_escalates_to_remaining_candidates_on_candidate_zero_failure() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("solution.py"), "return broken\n").unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();

    let backend_calls = Arc::new(AtomicUsize::new(0));
    let orch = TtsOrchestrator::new(
        AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            ..Default::default()
        },
        TtsConfig {
            candidates: 4,
            max_debug_rounds: 1,
            public_test_cmd: vec!["public".to_string()],
            adaptive_escalate: true,
            ..Default::default()
        },
        Some(Arc::new(SolutionCheckExecutor)),
        None,
    )
    .unwrap();

    let calls_ref = Arc::clone(&backend_calls);
    let res = orch
        .run_parallel("Fix solution.py", ws, move |idx| {
            calls_ref.fetch_add(1, Ordering::SeqCst);
            let script = match idx {
                2 => vec![
                    r#"<tool_call>{"name":"read","arguments":{"path":"solution.py"}}</tool_call>"#.to_string(),
                    r#"<tool_call>{"name":"edit","arguments":{"path":"solution.py","old_text":"broken","new_text":"general_fix"}}</tool_call>"#.to_string(),
                    "Candidate 2 fixed it.".to_string(),
                ],
                _ => vec![
                    "Broken r0.".to_string(),
                    "Broken r1.".to_string(),
                ],
            };
            Ok(Box::new(ScriptedBackend::new(script)))
        })
        .await
        .unwrap();

    assert_eq!(res.telemetry.candidate_count, 4);
    assert!(res.telemetry.escalated);
    assert_eq!(res.telemetry.candidates_executed, 4);
    assert_eq!(res.telemetry.selected_candidate_index, 2);
    assert!(backend_calls.load(Ordering::SeqCst) >= 4);
    assert!(fs::read_to_string(dir.path().join("solution.py"))
        .unwrap()
        .contains("general_fix"));
}

#[tokio::test]
async fn adaptive_tts_does_not_fast_path_when_candidate_zero_triggers_scope_guard() {
    use gorgon_agent::WriteScopePolicy;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("solution.py"), "return broken\n").unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();

    let backend_calls = Arc::new(AtomicUsize::new(0));
    let orch = TtsOrchestrator::new(
        AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            write_scope: WriteScopePolicy {
                allowed_write_globs: vec!["solution.py".to_string()],
                target_files: vec!["solution.py".to_string()],
                readonly_files: vec![],
                allow_test_modification: false,
            },
            ..Default::default()
        },
        TtsConfig {
            candidates: 2,
            max_debug_rounds: 0,
            max_distinguishing_tests: 0,
            public_test_cmd: vec!["public".to_string()],
            adaptive_escalate: true,
            ..Default::default()
        },
        Some(Arc::new(SolutionCheckExecutor)),
        None,
    )
    .unwrap();

    let calls_ref = Arc::clone(&backend_calls);
    let res = orch
        .run_parallel("Fix solution.py", ws, move |idx| {
            calls_ref.fetch_add(1, Ordering::SeqCst);
            let script = if idx == 0 {
                vec![
                    // Triggers BLOCKED_SCOPE_DENIED before fixing solution.py
                    r#"<tool_call>{"name":"write","arguments":{"path":"README.md","content":"bad"}}</tool_call>"#.to_string(),
                    r#"<tool_call>{"name":"read","arguments":{"path":"solution.py"}}</tool_call>"#.to_string(),
                    r#"<tool_call>{"name":"edit","arguments":{"path":"solution.py","old_text":"broken","new_text":"general_fix"}}</tool_call>"#.to_string(),
                    "Fixed after scope error.".to_string(),
                ]
            } else {
                vec![
                    r#"<tool_call>{"name":"read","arguments":{"path":"solution.py"}}</tool_call>"#.to_string(),
                    r#"<tool_call>{"name":"edit","arguments":{"path":"solution.py","old_text":"broken","new_text":"general_fix"}}</tool_call>"#.to_string(),
                    "Clean fix.".to_string(),
                ]
            };
            Ok(Box::new(ScriptedBackend::new(script)))
        })
        .await
        .unwrap();

    assert!(res.telemetry.escalated);
    assert_eq!(res.telemetry.candidates_executed, 2);
    assert_eq!(backend_calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        res.telemetry.selected_candidate_index, 1,
        "clean escalated candidate must beat tainted passing Candidate 0"
    );
    assert_eq!(res.selected_run.telemetry.scope_violations, 0);
    assert_eq!(res.selected_run.telemetry.test_tamper_violations, 0);
}

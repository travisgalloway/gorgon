//! Hermetic loopback HTTP/1.1 + SSE stateful model server parity tests.
//!
//! Spins up an in-process loopback server implementing `src/serve/server.py`'s exact
//! 5-endpoint + `DELETE` contract (`GET /v1/model/info`, `POST /v1/sessions`,
//! `POST /v1/sessions/{id}/stream`, `POST /v1/sessions/{id}/snapshot`,
//! `POST /v1/sessions/{id}/rewind`, `DELETE /v1/sessions/{id}`) plus an OpenAI-compatible
//! `/v1/chat/completions` fallback server, verifying ReAct execution, `snapshot`/`rewind`
//! rollback, and full POC + MVP benchmark parity across Linux, macOS, and Windows.

use std::collections::HashMap;
use std::convert::Infallible;
use std::fs;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use gorgon_agent::{
    default_mvp_tasks, run_benchmark, AgentConfig, AgentRuntime, BenchmarkOptions, BenchmarkStage,
    OpenAiBackend, PlanningPolicy, RunStatus, StatefulBackend,
};
use gorgon_tools::WorkspaceRoot;
use http::{Method, Request, Response, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::net::TcpListener;

#[derive(Debug, Clone)]
struct SessionState {
    script: Vec<String>,
    cursor: usize,
    next_snap: u64,
    snapshots: HashMap<u64, usize>,
    rewound_once: bool,
}

#[derive(Debug, Default)]
struct StatefulServerState {
    next_session: u64,
    sessions: HashMap<String, SessionState>,
    rewind_calls: usize,
    snapshot_calls: usize,
    delete_calls: usize,
    stream_prompts: Vec<String>,
    /// Optional fixed script for single-run tests; when `None`, routes by MVP prompt content.
    fixed_script: Option<(Vec<String>, Vec<String>)>,
}

fn json_resp(status: StatusCode, body: Value) -> Response<Full<Bytes>> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(body.to_string())))
        .unwrap()
}

fn sse_resp(events: String) -> Response<Full<Bytes>> {
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .body(Full::new(Bytes::from(events)))
        .unwrap()
}

fn select_mvp_script(prompt: &str) -> Vec<String> {
    for task in default_mvp_tasks() {
        if prompt.contains(&task.instruction) {
            return task.scripted_turns;
        }
    }
    vec!["Completed.".to_string()]
}

async fn spawn_stateful_server(
    fixed_script: Option<(Vec<String>, Vec<String>)>,
) -> (
    SocketAddr,
    Arc<Mutex<StatefulServerState>>,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::new(Mutex::new(StatefulServerState {
        fixed_script,
        ..Default::default()
    }));
    let state_clone = Arc::clone(&state);

    let handle = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let st = Arc::clone(&state_clone);
            tokio::spawn(async move {
                let io = TokioIo::new(stream);
                let svc = service_fn(move |req: Request<Incoming>| {
                    let st = Arc::clone(&st);
                    async move { handle_stateful_req(req, st).await }
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    (addr, state, handle)
}

async fn handle_stateful_req(
    req: Request<Incoming>,
    state: Arc<Mutex<StatefulServerState>>,
) -> Result<Response<Full<Bytes>>, Infallible> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let body_bytes = req
        .into_body()
        .collect()
        .await
        .map(|c| c.to_bytes())
        .unwrap_or_default();
    let body_json: Value = serde_json::from_slice(&body_bytes).unwrap_or_else(|_| json!({}));

    if method == Method::GET && path == "/v1/model/info" {
        let active = state.lock().unwrap().sessions.len();
        return Ok(json_resp(
            StatusCode::OK,
            json!({
                "vocab_size": 32000,
                "max_ctx": 8192,
                "supports_rewind": true,
                "backend": "loopback-stateful-test",
                "per_session_state_bytes": 1024,
                "max_concurrent": 16,
                "active_sessions": active,
                "lsp_masking": false
            }),
        ));
    }

    if method == Method::POST && path == "/v1/sessions" {
        let mut guard = state.lock().unwrap();
        guard.next_session += 1;
        let sid = body_json
            .get("session_id")
            .and_then(|v| v.as_str())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("sess-{}", guard.next_session));
        let initial_script = guard
            .fixed_script
            .as_ref()
            .map(|(pre, _)| pre.clone())
            .unwrap_or_default();
        guard.sessions.insert(
            sid.clone(),
            SessionState {
                script: initial_script,
                cursor: 0,
                next_snap: 0,
                snapshots: HashMap::new(),
                rewound_once: false,
            },
        );
        return Ok(json_resp(
            StatusCode::CREATED,
            json!({
                "session_id": sid,
                "supports_rewind": true,
                "rewind_depth": 16,
                "evicted_session_ids": []
            }),
        ));
    }

    if let Some(rest) = path.strip_prefix("/v1/sessions/") {
        if method == Method::DELETE && !rest.contains('/') {
            let mut guard = state.lock().unwrap();
            guard.delete_calls += 1;
            let existed = guard.sessions.remove(rest).is_some();
            return Ok(json_resp(
                StatusCode::OK,
                json!({ "session_id": rest, "deleted": existed }),
            ));
        }

        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() == 2 && method == Method::POST {
            let sid = parts[0];
            let action = parts[1];
            let mut guard = state.lock().unwrap();

            match action {
                "snapshot" => {
                    guard.snapshot_calls += 1;
                    let Some(sess) = guard.sessions.get_mut(sid) else {
                        return Ok(json_resp(
                            StatusCode::NOT_FOUND,
                            json!({"error": {"code": "not_found", "message": "unknown session"}}),
                        ));
                    };
                    sess.next_snap += 1;
                    let snap_id = sess.next_snap;
                    let cursor = sess.cursor;
                    sess.snapshots.insert(snap_id, cursor);
                    let retained: Vec<u64> = sess.snapshots.keys().copied().collect();
                    return Ok(json_resp(
                        StatusCode::OK,
                        json!({
                            "session_id": sid,
                            "snapshot_id": snap_id,
                            "depth": retained.len(),
                            "retained_snapshots": retained
                        }),
                    ));
                }
                "rewind" => {
                    guard.rewind_calls += 1;
                    let recovery_script = guard.fixed_script.as_ref().map(|(_, post)| post.clone());
                    let Some(sess) = guard.sessions.get_mut(sid) else {
                        return Ok(json_resp(
                            StatusCode::NOT_FOUND,
                            json!({"error": {"code": "not_found", "message": "unknown session"}}),
                        ));
                    };
                    let target_snap = body_json
                        .get("snapshot_id")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(1);
                    if let Some(&saved_cursor) = sess.snapshots.get(&target_snap) {
                        sess.cursor = saved_cursor;
                    }
                    if let Some(recovery) = recovery_script {
                        if !sess.rewound_once {
                            sess.script = recovery;
                            sess.cursor = 0;
                            sess.rewound_once = true;
                        }
                    }
                    let retained: Vec<u64> = sess.snapshots.keys().copied().collect();
                    return Ok(json_resp(
                        StatusCode::OK,
                        json!({
                            "session_id": sid,
                            "snapshot_id": target_snap,
                            "depth": retained.len(),
                            "retained_snapshots": retained
                        }),
                    ));
                }
                "stream" => {
                    let prompt = body_json
                        .get("prompt")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    guard.stream_prompts.push(prompt.to_string());
                    let Some(sess) = guard.sessions.get_mut(sid) else {
                        return Ok(json_resp(
                            StatusCode::NOT_FOUND,
                            json!({"error": {"code": "not_found", "message": "unknown session"}}),
                        ));
                    };
                    if sess.script.is_empty() {
                        sess.script = select_mvp_script(prompt);
                    }
                    let text = if sess.cursor < sess.script.len() {
                        let t = sess.script[sess.cursor].clone();
                        sess.cursor += 1;
                        t
                    } else {
                        "Done.".to_string()
                    };

                    // Stream in 12-char chunks to exercise IncrementalToolCallParser chunk boundaries.
                    let mut sse = String::new();
                    let chars: Vec<char> = text.chars().collect();
                    let mut idx = 0usize;
                    for chunk in chars.chunks(12) {
                        let piece: String = chunk.iter().collect();
                        let payload = json!({
                            "token_id": (idx as u32) + 1,
                            "text": piece,
                            "index": idx
                        });
                        sse.push_str(&format!("event: token\ndata: {payload}\n\n"));
                        idx += 1;
                    }
                    let done_payload = json!({
                        "session_id": sid,
                        "generated_tokens": idx,
                        "finish_reason": "stop",
                        "prompt_tokens": prompt.len().div_ceil(4),
                        "prefill_used": true
                    });
                    sse.push_str(&format!("event: done\ndata: {done_payload}\n\n"));
                    return Ok(sse_resp(sse));
                }
                _ => {}
            }
        }
    }

    Ok(json_resp(
        StatusCode::NOT_FOUND,
        json!({"error": {"code": "not_found", "message": format!("unhandled {method} {path}")}}),
    ))
}

#[tokio::test]
async fn stateful_server_react_loop_and_snapshot_rewind_on_failure() {
    // Pre-rewind script tries a blind edit (rejected by read-before-write safety gate).
    // After rewind, recovery script reads the file first, edits it, and finishes.
    let pre_rewind = vec![
        r#"<tool_call>{"name":"edit","arguments":{"path":"app.py","old_text":"return 1","new_text":"return 2"}}</tool_call>"#.to_string(),
    ];
    let post_rewind = vec![
        r#"<tool_call>{"name":"read","arguments":{"path":"app.py"}}</tool_call>"#.to_string(),
        r#"<tool_call>{"name":"edit","arguments":{"path":"app.py","old_text":"return 1","new_text":"return 2"}}</tool_call>"#.to_string(),
        "Recovered after rewind and updated app.py cleanly.".to_string(),
    ];

    let (addr, server_state, handle) = spawn_stateful_server(Some((pre_rewind, post_rewind))).await;

    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("app.py"), "def val():\n    return 1\n").unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();

    let mut backend = StatefulBackend::new(format!("http://{addr}"), 16).unwrap();
    let runtime = AgentRuntime::new(AgentConfig {
        rewind_on_failure: true,
        max_rewinds: 1,
        planning_policy: PlanningPolicy::None,
        ..Default::default()
    });

    let result = runtime
        .run("Update val() in app.py to return 2", ws, &mut backend)
        .await
        .unwrap();
    backend.close().await.unwrap();
    handle.abort();

    assert_eq!(result.status, RunStatus::Completed);
    assert_eq!(result.telemetry.rewind_count, 1);
    assert_eq!(result.rewind_snapshot_ids.len(), 1);
    assert!(result.turns[0].rewound);

    let updated = fs::read_to_string(dir.path().join("app.py")).unwrap();
    assert!(updated.contains("return 2"));

    let st = server_state.lock().unwrap();
    assert!(st.snapshot_calls >= 1);
    assert_eq!(st.rewind_calls, 1);
    // After Turn-1 rewind (which restores the pre-prefill session snapshot), Turn 2 MUST
    // re-send the full system prompt + initial task + tool error observation.
    assert!(st.stream_prompts.len() >= 2);
    assert!(
        st.stream_prompts[1].contains("Update val() in app.py to return 2")
            && st.stream_prompts[1].contains("read_before_write_required"),
        "post-rewind stateful prompt lost preamble or error context: {}",
        st.stream_prompts[1]
    );
    // PlanningPolicy::None must not leak a raw `{PLAN}` placeholder into the system prompt.
    assert!(
        !st.stream_prompts[0].contains("{PLAN}"),
        "raw {{PLAN}} leaked under PlanningPolicy::None"
    );
}

#[tokio::test]
async fn stateful_server_full_poc_and_mvp_benchmark_parity() {
    let (addr, server_state, handle) = spawn_stateful_server(None).await;
    let out_dir = TempDir::new().unwrap();
    let summary_path = out_dir.path().join("parity_summary.json");
    let transcript_path = out_dir.path().join("parity_transcript.jsonl");

    let opts = BenchmarkOptions {
        stage: BenchmarkStage::All,
        output_path: Some(summary_path.clone()),
        transcript_path: Some(transcript_path.clone()),
        ..Default::default()
    };

    let base_url = format!("http://{addr}");
    let summary = run_benchmark(&opts, |_task| {
        Ok(Box::new(StatefulBackend::new(base_url.clone(), 16)?))
    })
    .await
    .unwrap();
    handle.abort();

    assert!(summary.all_passed(), "summary failed: {summary:?}");
    assert!(summary.poc_passed);
    assert_eq!(summary.poc_checks.len(), 5);
    assert_eq!(summary.backend, "stateful");
    assert_eq!(summary.total_tasks, 3);
    assert_eq!(summary.passed_tasks, 3);
    assert_eq!(summary.pass_at_1, 1.0);
    assert_eq!(summary.pass_at_k, 1.0);
    assert!(summary_path.is_file());
    assert_eq!(
        fs::read_to_string(&transcript_path)
            .unwrap()
            .lines()
            .count(),
        3
    );

    let st = server_state.lock().unwrap();
    assert_eq!(
        st.delete_calls, 3,
        "each benchmark task must close its session"
    );
    assert!(st.sessions.is_empty(), "no leaked sessions after benchmark");
}

#[tokio::test]
async fn openai_compat_fallback_rewinds_via_history_prefix_truncation() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let turn_counter = Arc::new(Mutex::new(0usize));
    let stateful_endpoints_hit = Arc::new(Mutex::new(0usize));
    let seen_requests = Arc::new(Mutex::new(Vec::<Value>::new()));

    let counter_clone = Arc::clone(&turn_counter);
    let hit_clone = Arc::clone(&stateful_endpoints_hit);
    let seen_clone = Arc::clone(&seen_requests);

    let handle = tokio::spawn(async move {
        let responses = vec![
            r#"<tool_call>{"name":"edit","arguments":{"path":"oai.py","old_text":"x = 1","new_text":"x = 2"}}</tool_call>"#,
            r#"<tool_call>{"name":"read","arguments":{"path":"oai.py"}}</tool_call>"#,
            r#"<tool_call>{"name":"edit","arguments":{"path":"oai.py","old_text":"x = 1","new_text":"x = 2"}}</tool_call>"#,
            "Patched oai.py cleanly via OpenAI fallback.",
        ];
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let counter = Arc::clone(&counter_clone);
            let hits = Arc::clone(&hit_clone);
            let seen = Arc::clone(&seen_clone);
            let resps = responses.clone();
            tokio::spawn(async move {
                let io = TokioIo::new(stream);
                let svc = service_fn(move |req: Request<Incoming>| {
                    let counter = Arc::clone(&counter);
                    let hits = Arc::clone(&hits);
                    let seen = Arc::clone(&seen);
                    let resps = resps.clone();
                    async move {
                        let path = req.uri().path().to_string();
                        if path.contains("/snapshot") || path.contains("/rewind") {
                            *hits.lock().unwrap() += 1;
                        }
                        let body = req
                            .into_body()
                            .collect()
                            .await
                            .map(|c| c.to_bytes())
                            .unwrap_or_default();
                        if let Ok(val) = serde_json::from_slice::<Value>(&body) {
                            seen.lock().unwrap().push(val);
                        }
                        let mut c = counter.lock().unwrap();
                        let text = resps.get(*c).copied().unwrap_or("Done.");
                        *c += 1;
                        let chunk1 = json!({
                            "choices": [{"delta": {"content": text}, "finish_reason": null}]
                        });
                        let chunk2 = json!({
                            "choices": [{"delta": {}, "finish_reason": "stop"}]
                        });
                        let sse = format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n");
                        Ok::<_, Infallible>(sse_resp(sse))
                    }
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("oai.py"), "x = 1\n").unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();

    let mut backend = OpenAiBackend::new(format!("http://{addr}"), "test-model", None, 16).unwrap();
    let runtime = AgentRuntime::new(AgentConfig {
        rewind_on_failure: true,
        max_rewinds: 1,
        planning_policy: PlanningPolicy::None,
        ..Default::default()
    });
    let res = runtime
        .run("Set x = 2 in oai.py", ws, &mut backend)
        .await
        .unwrap();
    handle.abort();

    assert_eq!(res.status, RunStatus::Completed);
    assert_eq!(res.telemetry.rewind_count, 1);
    assert_eq!(*stateful_endpoints_hit.lock().unwrap(), 0);
    assert!(fs::read_to_string(dir.path().join("oai.py"))
        .unwrap()
        .contains("x = 2"));

    // Verify Turn-1 rewind on OpenAiBackend re-seeded system + initial user task on Turn 2
    // instead of sending a bare tool-error message with no system prompt!
    let reqs = seen_requests.lock().unwrap();
    assert!(reqs.len() >= 2);
    let turn2_msgs = reqs[1]["messages"].as_array().unwrap();
    assert_eq!(turn2_msgs[0]["role"], "system");
    assert_eq!(turn2_msgs[1]["role"], "user");
    assert!(turn2_msgs[1]["content"]
        .as_str()
        .unwrap()
        .contains("Set x = 2 in oai.py"));
    assert!(turn2_msgs[2]["content"]
        .as_str()
        .unwrap()
        .contains("read_before_write_required"));
}

#[tokio::test]
async fn stateful_server_turn2_rewind_preserves_turn1_observation_and_turn2_error() {
    // Turn 1: `read` succeeds (producing UNIQUE_TURN1_MARKER).
    // Turn 2: `edit` fails with a non-matching old_text -> rewinds to Turn 2's pre-stream snapshot.
    // Turn 3 (post-rewind): MUST receive BOTH Turn 1's `read` observation AND Turn 2's error!
    let pre_rewind = vec![
        r#"<tool_call>{"name":"read","arguments":{"path":"app.py"}}</tool_call>"#.to_string(),
        r#"<tool_call>{"name":"edit","arguments":{"path":"app.py","old_text":"NON_EXISTENT_SENTINEL","new_text":"return 2"}}</tool_call>"#.to_string(),
    ];
    let post_rewind = vec![
        r#"<tool_call>{"name":"edit","arguments":{"path":"app.py","old_text":"return 1","new_text":"return 2"}}</tool_call>"#.to_string(),
        "Recovered cleanly after Turn-2 rewind.".to_string(),
    ];

    let (addr, server_state, handle) = spawn_stateful_server(Some((pre_rewind, post_rewind))).await;

    let dir = TempDir::new().unwrap();
    fs::write(
        dir.path().join("app.py"),
        "# UNIQUE_TURN1_MARKER\ndef val():\n    return 1\n",
    )
    .unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();

    let mut backend = StatefulBackend::new(format!("http://{addr}"), 16).unwrap();
    let runtime = AgentRuntime::new(AgentConfig {
        rewind_on_failure: true,
        max_rewinds: 1,
        planning_policy: PlanningPolicy::None,
        ..Default::default()
    });

    let result = runtime
        .run("Update val() in app.py to return 2", ws, &mut backend)
        .await
        .unwrap();
    backend.close().await.unwrap();
    handle.abort();

    assert_eq!(result.status, RunStatus::Completed);
    assert_eq!(result.telemetry.rewind_count, 1);
    assert!(!result.turns[0].rewound);
    assert!(result.turns[1].rewound);
    assert!(fs::read_to_string(dir.path().join("app.py"))
        .unwrap()
        .contains("return 2"));

    let st = server_state.lock().unwrap();
    assert_eq!(st.rewind_calls, 1);
    assert!(st.stream_prompts.len() >= 3);
    let turn3_prompt = &st.stream_prompts[2];
    assert!(
        turn3_prompt.contains("UNIQUE_TURN1_MARKER"),
        "Turn 3 stateful prompt dropped Turn 1's read observation after Turn-2 rewind: {turn3_prompt}"
    );
    assert!(
        turn3_prompt.contains("\"is_error\":true"),
        "Turn 3 stateful prompt missing Turn 2's error observation: {turn3_prompt}"
    );
}

#[tokio::test]
async fn openai_backend_syncs_updated_plan_and_compacted_history_on_turn2_plus() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let turn_counter = Arc::new(Mutex::new(0usize));
    let seen_requests = Arc::new(Mutex::new(Vec::<Value>::new()));

    let counter_clone = Arc::clone(&turn_counter);
    let seen_clone = Arc::clone(&seen_requests);

    let handle = tokio::spawn(async move {
        let responses = vec![
            r#"<tool_call>{"name":"read","arguments":{"path":"big.txt"}}</tool_call>"#,
            r#"<tool_call>{"name":"update_plan","arguments":{"plan":"- [ ] 1. Read big.txt\n- [ ] 2. Finish"}}</tool_call>"#,
            r#"<tool_call>{"name":"read","arguments":{"path":"small.txt"}}</tool_call>"#,
            r#"<tool_call>{"name":"update_plan","arguments":{"updates":[{"step":1,"completed":true},{"step":2,"completed":true}]}}</tool_call>"#,
            "All plan steps complete.",
        ];
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let counter = Arc::clone(&counter_clone);
            let seen = Arc::clone(&seen_clone);
            let resps = responses.clone();
            tokio::spawn(async move {
                let io = TokioIo::new(stream);
                let svc = service_fn(move |req: Request<Incoming>| {
                    let counter = Arc::clone(&counter);
                    let seen = Arc::clone(&seen);
                    let resps = resps.clone();
                    async move {
                        let body = req
                            .into_body()
                            .collect()
                            .await
                            .map(|c| c.to_bytes())
                            .unwrap_or_default();
                        if let Ok(val) = serde_json::from_slice::<Value>(&body) {
                            seen.lock().unwrap().push(val);
                        }
                        let mut c = counter.lock().unwrap();
                        let text = resps.get(*c).copied().unwrap_or("Done.");
                        *c += 1;
                        let chunk1 = json!({
                            "choices": [{"delta": {"content": text}, "finish_reason": null}]
                        });
                        let chunk2 = json!({
                            "choices": [{"delta": {}, "finish_reason": "stop"}]
                        });
                        let sse = format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n");
                        Ok::<_, Infallible>(sse_resp(sse))
                    }
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    let dir = TempDir::new().unwrap();
    // Large enough file to trigger context compaction under a small max_context_tokens budget.
    let big_body = "line_payload_for_compaction_test_0123456789\n".repeat(120);
    fs::write(dir.path().join("big.txt"), &big_body).unwrap();
    fs::write(dir.path().join("small.txt"), "ok\n").unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();

    let mut backend = OpenAiBackend::new(format!("http://{addr}"), "test-model", None, 16).unwrap();
    let mut cfg = AgentConfig {
        rewind_on_failure: false,
        planning_policy: PlanningPolicy::Frontier,
        ..Default::default()
    };
    cfg.compaction.max_context_tokens = 900;
    cfg.compaction.protect_recent_turns = 2;
    let runtime = AgentRuntime::new(cfg);

    let res = runtime
        .run("Plan and read big.txt", ws, &mut backend)
        .await
        .unwrap();
    handle.abort();

    assert_eq!(res.status, RunStatus::ExitGateCompleted);
    assert!(
        res.telemetry.compaction_events >= 1,
        "expected compaction to trigger during multi-turn run"
    );

    let reqs = seen_requests.lock().unwrap();
    assert!(reqs.len() >= 4);

    // Turn 3's system message must reflect the updated {PLAN} created on Turn 2.
    let turn3_sys = reqs[2]["messages"][0]["content"].as_str().unwrap();
    assert!(
        turn3_sys.contains("- [ ] 1. Read big.txt"),
        "Turn 3 OpenAI request missed updated {{PLAN}} in system prompt: {turn3_sys}"
    );

    // Turn 4's request must include the compacted history (not the uncompacted raw big_body).
    let turn4_serialized = reqs[3]["messages"].to_string();
    assert!(
        turn4_serialized.len() < big_body.len() + 2500,
        "Turn 4 OpenAI request did not receive compacted history (len={})",
        turn4_serialized.len()
    );
}

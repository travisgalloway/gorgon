//! End-to-end dual-backend integration tests (`#427`):
//!
//! 1. In-process `gorgon-serve` `axum` router (`/v1/chat/completions` with `PrefixStateCache`
//!    and `StreamTagFsm` emitting structured OpenAI `delta.tool_calls` and `delta.reasoning_content`)
//!    driven by `gorgon-agent` (`OpenAiBackend` + `AgentRuntime` + `LocalProcessCommandExecutor`).
//! 2. Loopback 5-endpoint stateful server (`src/serve/server.py` contract: `info`, `sessions`,
//!    `stream`, `snapshot`, `rewind`, `delete`) driven by `StatefulBackend` + `AgentRuntime`,
//!    exercising `write`, `read`, `edit`, `run_command`, safety gates, compaction, and rewind.

use std::collections::HashMap;
use std::convert::Infallible;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use candle_core::{Device, Tensor};
use gorgon_agent::{
    AgentConfig, AgentRuntime, CompactionConfig, FailureMode, OpenAiBackend, PlanningPolicy,
    RunStatus, StatefulBackend,
};
use gorgon_serve::engine::config::ModelConfig;
use gorgon_serve::engine::{Engine, EngineState, ReplayBuffer, StateSnapshot, VerifyBlockOutput};
use gorgon_serve::error::Result as ServeResult;
use gorgon_serve::{
    build_router, SchedulerConfig, SchedulerHandle, ServeTokenizer, SpeculativeConfig,
};
use gorgon_tools::{LocalProcessCommandExecutor, WorkspaceRoot};
use http::{Method, Request, Response, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::net::TcpListener;

fn platform_echo_argv(msg: &str) -> Vec<String> {
    #[cfg(windows)]
    {
        vec!["cmd".to_string(), "/C".to_string(), format!("echo {msg}")]
    }
    #[cfg(not(windows))]
    {
        vec![
            "sh".to_string(),
            "-c".to_string(),
            format!("printf '%s\\n' '{msg}'"),
        ]
    }
}

/// Deterministic scripted `gorgon-serve` `Engine` emitting turn-by-turn responses with
/// `<think>` and `<tool_call>` blocks so `gorgon-serve`'s `StreamTagFsm` emits real OpenAI
/// `delta.reasoning_content` and `delta.tool_calls` SSE frames while tracking prefix-cache hits.
struct TurnScriptedServeEngine {
    cfg: ModelConfig,
    turns: Vec<Vec<u32>>,
    cursor: AtomicUsize,
    prefix_cache_hits: Arc<AtomicUsize>,
}

impl TurnScriptedServeEngine {
    fn new(responses: Vec<String>, prefix_cache_hits: Arc<AtomicUsize>) -> Self {
        let cfg: ModelConfig = serde_json::from_str(
            r#"{
                "d_model": 16,
                "n_layers": 1,
                "d_state": 8,
                "expand": 2,
                "d_conv": 2,
                "head_dim": 16,
                "vocab_size": 256
            }"#,
        )
        .unwrap();
        let turns = responses
            .into_iter()
            .map(|r| {
                let mut seq: Vec<u32> = r.bytes().map(u32::from).collect();
                seq.push(0); // EOS
                seq
            })
            .collect();
        Self {
            cfg,
            turns,
            cursor: AtomicUsize::new(0),
            prefix_cache_hits,
        }
    }

    fn next_seq(&self) -> Vec<u32> {
        let idx = self.cursor.fetch_add(1, Ordering::SeqCst);
        self.turns.get(idx).cloned().unwrap_or_else(|| {
            let mut seq: Vec<u32> = b"Done.".iter().map(|&b| u32::from(b)).collect();
            seq.push(0);
            seq
        })
    }

    fn one_hot_logits(&self, tok: u32) -> ServeResult<Tensor> {
        let mut v = vec![-10.0f32; self.cfg.vocab_size];
        v[(tok as usize) % self.cfg.vocab_size] = 10.0;
        Ok(Tensor::from_vec(v, (1, self.cfg.vocab_size), &Device::Cpu)?)
    }
}

impl Engine for TurnScriptedServeEngine {
    fn init_state(&self) -> ServeResult<EngineState> {
        Ok(EngineState {
            layer_states: Vec::new(),
            engram_states: Vec::new(),
            engram_token_history: Vec::new(),
            position: 0,
            last_trunk_hidden: None,
        })
    }

    fn prefill(&mut self, _tokens: &[u32]) -> ServeResult<(Tensor, EngineState)> {
        let seq = self.next_seq();
        let first = seq[0];
        let mut state = self.init_state()?;
        state.engram_token_history = seq;
        state.position = 1;
        let logits = self.one_hot_logits(first)?.unsqueeze(1)?;
        Ok((logits, state))
    }

    fn prefill_with_state(
        &mut self,
        tokens: &[u32],
        state: &mut EngineState,
    ) -> ServeResult<Tensor> {
        self.prefix_cache_hits.fetch_add(1, Ordering::SeqCst);
        let (logits, new_st) = self.prefill(tokens)?;
        *state = new_st;
        Ok(logits)
    }

    fn step(&mut self, _token: u32, state: &mut EngineState) -> ServeResult<Tensor> {
        let idx = state.position;
        let tok = state.engram_token_history.get(idx).copied().unwrap_or(0);
        state.position += 1;
        self.one_hot_logits(tok)
    }

    fn verify_block(
        &mut self,
        tokens: &[u32],
        state: &mut EngineState,
        _moe_budget: Option<usize>,
    ) -> ServeResult<VerifyBlockOutput> {
        let mut rows = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            rows.push(self.step(tok, state)?.unsqueeze(1)?);
        }
        let refs: Vec<&Tensor> = rows.iter().collect();
        let logits = Tensor::cat(&refs, 1)?;
        Ok(VerifyBlockOutput {
            logits,
            replay: ReplayBuffer {
                pre_position: state.position.saturating_sub(tokens.len()),
                tokens: tokens.to_vec(),
                pre_engram_history: state.engram_token_history.clone(),
                layer_replays: Vec::new(),
                engram_replays: Vec::new(),
                pre_last_trunk_hidden: None,
                trunk_hiddens: None,
            },
            max_active_experts: 0,
        })
    }

    fn commit_verify_block(
        &self,
        state: &mut EngineState,
        replay: &ReplayBuffer,
        accepted: usize,
    ) -> ServeResult<()> {
        state.position = replay.pre_position + accepted;
        Ok(())
    }

    fn draft_mtp(
        &self,
        _state: &EngineState,
        _last_token: u32,
        _max_k: usize,
    ) -> ServeResult<Vec<u32>> {
        Ok(Vec::new())
    }

    fn snapshot(&self, state: &EngineState) -> StateSnapshot {
        StateSnapshot {
            state: state.clone(),
        }
    }

    fn restore(&self, snapshot: &StateSnapshot) -> EngineState {
        snapshot.state.clone()
    }

    fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }
}

#[tokio::test]
async fn e2e_agent_drives_live_gorgon_serve_router_with_delta_tool_calls_and_prefix_cache() {
    let dir = TempDir::new().unwrap();
    fs::write(
        dir.path().join("lib.rs"),
        "pub fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\n",
    )
    .unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();

    let echo_cmd = platform_echo_argv("verify-ok");
    let run_cmd_call = format!(
        "<think>verify via sandbox and complete plan</think><tool_call>{}</tool_call><tool_call>{}</tool_call>",
        json!({"name": "run_command", "arguments": {"cmd": echo_cmd}}),
        json!({"name": "update_plan", "arguments": {"updates": [{"step": 1, "completed": true}, {"step": 2, "completed": true}]}})
    );

    // Multi-turn ReAct script emitted through gorgon-serve's StreamTagFsm -> OpenAI delta.tool_calls:
    // Turn 1: update_plan + glob
    // Turn 2: blind edit on lib.rs (rejected by read-before-write safety gate!)
    // Turn 3: read lib.rs
    // Turn 4: edit lib.rs + write helper.rs + grep
    // Turn 5: run_command verification
    // Turn 6: final response
    let responses = vec![
        concat!(
            "<think>plan and discover files</think>",
            r#"<tool_call>{"name":"update_plan","arguments":{"plan":"- [ ] 1. Fix add\n- [ ] 2. Verify"}}</tool_call>"#,
            r#"<tool_call>{"name":"glob","arguments":{"pattern":"*.rs"}}</tool_call>"#
        )
        .to_string(),
        r#"<tool_call>{"name":"edit","arguments":{"path":"lib.rs","old_text":"a - b","new_text":"a + b"}}</tool_call>"#.to_string(),
        r#"<tool_call>{"name":"read","arguments":{"path":"lib.rs"}}</tool_call>"#.to_string(),
        concat!(
            r#"<tool_call>{"name":"edit","arguments":{"path":"lib.rs","old_text":"a - b","new_text":"a + b"}}</tool_call>"#,
            r#"<tool_call>{"name":"write","arguments":{"path":"src/helper.rs","content":"pub const OK: bool = true;\n"}}</tool_call>"#,
            r#"<tool_call>{"name":"grep","arguments":{"pattern":"a \\+ b"}}</tool_call>"#
        )
        .to_string(),
        run_cmd_call,
        "Fixed `add` in lib.rs, created src/helper.rs, and verified via sandbox.".to_string(),
    ];

    let prefix_hits = Arc::new(AtomicUsize::new(0));
    let engine = TurnScriptedServeEngine::new(responses, Arc::clone(&prefix_hits));
    let sched = SchedulerHandle::spawn(
        Box::new(engine),
        ServeTokenizer::byte_fallback(256),
        SchedulerConfig {
            model_id: "gorgon-v2-e2e".to_string(),
            cache_entries: 16,
            quantum_tokens: 16,
            speculative: SpeculativeConfig::default(),
        },
    );
    let app = build_router(sched);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let mut backend =
        OpenAiBackend::new(format!("http://{addr}"), "gorgon-v2-e2e", None, 16).unwrap();

    let runtime = AgentRuntime::new(AgentConfig {
        max_turns: 12,
        max_gen_tokens: 512,
        rewind_on_failure: false,
        planning_policy: PlanningPolicy::SubFrontier,
        command_executor: Some(Arc::new(LocalProcessCommandExecutor::new())),
        ..Default::default()
    });

    let res = runtime
        .run("Fix add in lib.rs and add src/helper.rs", ws, &mut backend)
        .await
        .unwrap();

    assert_eq!(res.status, RunStatus::Completed);
    assert_eq!(res.turns.len(), 6);
    assert!(res.final_response.contains("Fixed `add`"));

    // Verify safety gate caught Turn 2 blind edit and recorded telemetry.
    assert_eq!(
        res.telemetry
            .failure_counts
            .count(FailureMode::ReadBeforeWriteViolation),
        1
    );

    // Verify Turn 5 run_command succeeded in sandbox.
    let cmd_obs = &res.turns[4].tool_observations[0];
    assert_eq!(cmd_obs.name, "run_command");
    assert!(!cmd_obs.is_error);
    assert!(cmd_obs.output["stdout"]
        .as_str()
        .unwrap()
        .contains("verify-ok"));

    // Verify workspace mutations.
    assert!(fs::read_to_string(dir.path().join("lib.rs"))
        .unwrap()
        .contains("a + b"));
    assert_eq!(
        fs::read_to_string(dir.path().join("src/helper.rs")).unwrap(),
        "pub const OK: bool = true;\n"
    );

    // Verify gorgon-serve PrefixStateCache hit across multi-turn ReAct requests!
    assert!(
        prefix_hits.load(Ordering::SeqCst) >= 1,
        "expected gorgon-serve PrefixStateCache reuse across turns"
    );

    server_handle.abort();
}

#[derive(Debug, Default)]
struct StatefulMockState {
    next_id: u64,
    sessions: HashMap<String, (usize, HashMap<u64, usize>, u64)>,
    script: Vec<String>,
    rewind_calls: usize,
    delete_calls: usize,
}

#[tokio::test]
async fn e2e_agent_drives_stateful_5_endpoint_server_with_write_run_command_compaction_and_rewind()
{
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("app.txt"), "status=broken\n").unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();

    let echo_cmd = platform_echo_argv("stateful-ok");
    let script = vec![
        // Turn 1: blind edit -> rejected by safety gate -> triggers POST /v1/sessions/{id}/rewind!
        r#"<tool_call>{"name":"edit","arguments":{"path":"app.txt","old_text":"broken","new_text":"ok"}}</tool_call>"#.to_string(),
        // Turn 2: read app.txt (after rewind)
        r#"<tool_call>{"name":"read","arguments":{"path":"app.txt"}}</tool_call>"#.to_string(),
        // Turn 3: edit app.txt + write notes.txt
        concat!(
            r#"<tool_call>{"name":"edit","arguments":{"path":"app.txt","old_text":"broken","new_text":"ok"}}</tool_call>"#,
            r#"<tool_call>{"name":"write","arguments":{"path":"docs/notes.txt","content":"verified\n"}}</tool_call>"#
        )
        .to_string(),
        // Turn 4: run_command verification
        format!(
            "<tool_call>{}</tool_call>",
            json!({"name": "run_command", "arguments": {"cmd": echo_cmd}})
        ),
        // Turn 5: complete
        "Stateful E2E task completed.".to_string(),
    ];

    let state = Arc::new(Mutex::new(StatefulMockState {
        script,
        ..Default::default()
    }));
    let state_srv = Arc::clone(&state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let st = Arc::clone(&state_srv);
            tokio::spawn(async move {
                let _ = http1::Builder::new()
                    .serve_connection(
                        TokioIo::new(stream),
                        service_fn(move |req: Request<Incoming>| {
                            let st = Arc::clone(&st);
                            async move {
                                let method = req.method().clone();
                                let path = req.uri().path().to_string();
                                let body = req
                                    .into_body()
                                    .collect()
                                    .await
                                    .map(|b| b.to_bytes())
                                    .unwrap_or_default();
                                let val: Value =
                                    serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
                                let mut g = st.lock().unwrap();

                                let resp = if method == Method::POST && path == "/v1/sessions" {
                                    g.next_id += 1;
                                    let sid = format!("s-{}", g.next_id);
                                    g.sessions.insert(sid.clone(), (0, HashMap::new(), 0));
                                    Response::builder()
                                        .status(StatusCode::CREATED)
                                        .header("content-type", "application/json")
                                        .body(Full::new(Bytes::from(
                                            json!({
                                                "session_id": sid,
                                                "supports_rewind": true,
                                                "rewind_depth": 16,
                                                "evicted_session_ids": []
                                            })
                                            .to_string(),
                                        )))
                                        .unwrap()
                                } else if let Some(rest) = path.strip_prefix("/v1/sessions/") {
                                    let parts: Vec<&str> = rest.split('/').collect();
                                    let sid = parts[0];
                                    match (method, parts.get(1).copied()) {
                                        (Method::POST, Some("snapshot")) => {
                                            let sess = g.sessions.get_mut(sid).unwrap();
                                            let snap_id = sess.2;
                                            sess.2 += 1;
                                            let cur = sess.0;
                                            sess.1.insert(snap_id, cur);
                                            let retained: Vec<u64> =
                                                sess.1.keys().copied().collect();
                                            Response::builder()
                                                .status(StatusCode::OK)
                                                .header("content-type", "application/json")
                                                .body(Full::new(Bytes::from(
                                                    json!({
                                                        "session_id": sid,
                                                        "snapshot_id": snap_id,
                                                        "depth": retained.len(),
                                                        "retained_snapshots": retained
                                                    })
                                                    .to_string(),
                                                )))
                                                .unwrap()
                                        }
                                        (Method::POST, Some("rewind")) => {
                                            g.rewind_calls += 1;
                                            let snap_id = val["snapshot_id"].as_u64().unwrap_or(0);
                                            let sess = g.sessions.get_mut(sid).unwrap();
                                            let retained: Vec<u64> =
                                                sess.1.keys().copied().collect();
                                            Response::builder()
                                                .status(StatusCode::OK)
                                                .header("content-type", "application/json")
                                                .body(Full::new(Bytes::from(
                                                    json!({
                                                        "session_id": sid,
                                                        "snapshot_id": snap_id,
                                                        "depth": retained.len(),
                                                        "retained_snapshots": retained
                                                    })
                                                    .to_string(),
                                                )))
                                                .unwrap()
                                        }
                                        (Method::POST, Some("stream")) => {
                                            let cur = {
                                                let sess = g.sessions.get_mut(sid).unwrap();
                                                let c = sess.0;
                                                sess.0 += 1;
                                                c
                                            };
                                            let text = g
                                                .script
                                                .get(cur)
                                                .cloned()
                                                .unwrap_or_else(|| "Done.".to_string());
                                            let sse = format!(
                                                "event: token\ndata: {}\n\nevent: done\ndata: {}\n\n",
                                                json!({"token_id": 1, "text": text, "index": 0}),
                                                json!({
                                                    "session_id": sid,
                                                    "generated_tokens": 1,
                                                    "finish_reason": "stop",
                                                    "prompt_tokens": 8,
                                                    "prefill_used": true
                                                })
                                            );
                                            Response::builder()
                                                .status(StatusCode::OK)
                                                .header("content-type", "text/event-stream")
                                                .body(Full::new(Bytes::from(sse)))
                                                .unwrap()
                                        }
                                        (Method::DELETE, None) => {
                                            g.delete_calls += 1;
                                            g.sessions.remove(sid);
                                            Response::builder()
                                                .status(StatusCode::OK)
                                                .header("content-type", "application/json")
                                                .body(Full::new(Bytes::from(
                                                    json!({"session_id": sid, "deleted": true})
                                                        .to_string(),
                                                )))
                                                .unwrap()
                                        }
                                        _ => Response::builder()
                                            .status(StatusCode::NOT_FOUND)
                                            .body(Full::new(Bytes::new()))
                                            .unwrap(),
                                    }
                                } else {
                                    Response::builder()
                                        .status(StatusCode::NOT_FOUND)
                                        .body(Full::new(Bytes::new()))
                                        .unwrap()
                                };
                                Ok::<_, Infallible>(resp)
                            }
                        }),
                    )
                    .await;
            });
        }
    });

    let mut backend = StatefulBackend::new(format!("http://{addr}"), 16).unwrap();
    let runtime = AgentRuntime::new(AgentConfig {
        max_turns: 10,
        rewind_on_failure: true,
        max_rewinds: 2,
        planning_policy: PlanningPolicy::None,
        compaction: CompactionConfig {
            max_context_tokens: 120,
            ..Default::default()
        },
        command_executor: Some(Arc::new(LocalProcessCommandExecutor::new())),
        ..Default::default()
    });

    let res = runtime
        .run("Fix app.txt and create docs/notes.txt", ws, &mut backend)
        .await
        .unwrap();
    backend.close().await.unwrap();

    assert_eq!(res.status, RunStatus::Completed);
    assert_eq!(res.telemetry.rewind_count, 1);
    assert_eq!(
        res.telemetry
            .failure_counts
            .count(FailureMode::ReadBeforeWriteViolation),
        1
    );
    assert!(fs::read_to_string(dir.path().join("app.txt"))
        .unwrap()
        .contains("status=ok"));
    assert_eq!(
        fs::read_to_string(dir.path().join("docs/notes.txt")).unwrap(),
        "verified\n"
    );

    let g = state.lock().unwrap();
    assert_eq!(g.rewind_calls, 1);
    assert_eq!(g.delete_calls, 1);
    assert!(g.sessions.is_empty());

    server.abort();
}

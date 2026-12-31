//! End-to-end integration tests spawning the compiled `gorgon` CLI binary against
//! a loopback stateful HTTP/SSE model server across Linux, macOS, and Windows.

use std::collections::HashMap;
use std::convert::Infallible;
use std::fs;
use std::net::SocketAddr;
use std::process::Command;
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use gorgon_agent::default_mvp_tasks;
use http::{Method, Request, Response, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::net::TcpListener;

#[derive(Default)]
struct ServerState {
    next_id: u64,
    sessions: HashMap<String, (Vec<String>, usize)>,
    deleted_sessions: Vec<String>,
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

async fn spawn_loopback_stateful_server() -> (
    SocketAddr,
    Arc<Mutex<ServerState>>,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::new(Mutex::new(ServerState::default()));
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
                    async move {
                        let method = req.method().clone();
                        let path = req.uri().path().to_string();
                        let body = req
                            .into_body()
                            .collect()
                            .await
                            .map(|c| c.to_bytes())
                            .unwrap_or_default();
                        let body_json: Value =
                            serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));

                        if method == Method::POST && path == "/v1/sessions" {
                            let mut guard = st.lock().unwrap();
                            guard.next_id += 1;
                            let sid = format!("cli-sess-{}", guard.next_id);
                            guard.sessions.insert(sid.clone(), (Vec::new(), 0));
                            return Ok::<_, Infallible>(json_resp(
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
                                let mut guard = st.lock().unwrap();
                                let existed = guard.sessions.remove(rest).is_some();
                                guard.deleted_sessions.push(rest.to_string());
                                return Ok(json_resp(
                                    StatusCode::OK,
                                    json!({ "session_id": rest, "deleted": existed }),
                                ));
                            }
                            let parts: Vec<&str> = rest.split('/').collect();
                            if parts.len() == 2 && method == Method::POST {
                                let sid = parts[0];
                                let action = parts[1];
                                let mut guard = st.lock().unwrap();
                                match action {
                                    "snapshot" => {
                                        return Ok(json_resp(
                                            StatusCode::OK,
                                            json!({
                                                "session_id": sid,
                                                "snapshot_id": 1,
                                                "depth": 1,
                                                "retained_snapshots": [1]
                                            }),
                                        ));
                                    }
                                    "stream" => {
                                        let prompt = body_json
                                            .get("prompt")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("");
                                        let entry = guard
                                            .sessions
                                            .entry(sid.to_string())
                                            .or_insert_with(|| (Vec::new(), 0));
                                        if entry.0.is_empty() {
                                            if prompt.contains("Fix hello.txt") {
                                                entry.0 = vec![
                                                    r#"<tool_call>{"name":"read","arguments":{"path":"hello.txt"}}</tool_call>"#.to_string(),
                                                    r#"<tool_call>{"name":"edit","arguments":{"path":"hello.txt","old_text":"world","new_text":"gorgon"}}</tool_call>"#.to_string(),
                                                    "Updated hello.txt to greet gorgon.".to_string(),
                                                ];
                                            } else {
                                                let mut matched = None;
                                                for task in default_mvp_tasks() {
                                                    if prompt.contains(&task.instruction) {
                                                        matched = Some(task.scripted_turns);
                                                        break;
                                                    }
                                                }
                                                entry.0 = matched
                                                    .unwrap_or_else(|| vec!["Done.".to_string()]);
                                            }
                                        }
                                        let text = if entry.1 < entry.0.len() {
                                            let t = entry.0[entry.1].clone();
                                            entry.1 += 1;
                                            t
                                        } else {
                                            "Done.".to_string()
                                        };
                                        let tok = json!({"token_id": 1, "text": text, "index": 0});
                                        let done = json!({
                                            "session_id": sid,
                                            "generated_tokens": 1,
                                            "finish_reason": "stop",
                                            "prompt_tokens": 10,
                                            "prefill_used": true
                                        });
                                        let sse = format!(
                                            "event: token\ndata: {tok}\n\nevent: done\ndata: {done}\n\n"
                                        );
                                        return Ok(sse_resp(sse));
                                    }
                                    _ => {}
                                }
                            }
                        }

                        Ok(json_resp(
                            StatusCode::NOT_FOUND,
                            json!({"error": {"code": "not_found", "message": "not found"}}),
                        ))
                    }
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    (addr, state, handle)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cli_run_and_benchmark_against_loopback_stateful_server() {
    let bin = env!("CARGO_BIN_EXE_gorgon").to_string();
    let (addr, server_state, handle) = spawn_loopback_stateful_server().await;
    let server_url = format!("http://{addr}");

    // 1. Test `gorgon run`
    let ws_dir = TempDir::new().unwrap();
    fs::write(ws_dir.path().join("hello.txt"), "hello world\n").unwrap();
    let run_transcript = ws_dir.path().join("run.jsonl");

    let bin_run = bin.clone();
    let ws_arg = ws_dir.path().to_str().unwrap().to_string();
    let srv_arg = server_url.clone();
    let tr_arg = run_transcript.to_str().unwrap().to_string();
    let run_out = tokio::task::spawn_blocking(move || {
        Command::new(bin_run)
            .args([
                "run",
                "--prompt",
                "Fix hello.txt",
                "--workspace",
                &ws_arg,
                "--server",
                &srv_arg,
                "--planning",
                "none",
                "--transcript",
                &tr_arg,
            ])
            .output()
            .expect("spawn gorgon run")
    })
    .await
    .unwrap();

    assert!(
        run_out.status.success(),
        "gorgon run failed: stdout={} stderr={}",
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr)
    );
    assert!(String::from_utf8_lossy(&run_out.stdout).contains("gorgon"));
    assert!(fs::read_to_string(ws_dir.path().join("hello.txt"))
        .unwrap()
        .contains("hello gorgon"));
    assert!(run_transcript.is_file());

    // 2. Test `gorgon benchmark --stage all` against the loopback stateful server
    let out_dir = TempDir::new().unwrap();
    let summary_json = out_dir.path().join("summary.json");
    let bench_jsonl = out_dir.path().join("bench.jsonl");

    let sum_arg = summary_json.to_str().unwrap().to_string();
    let btr_arg = bench_jsonl.to_str().unwrap().to_string();
    let bench_out = tokio::task::spawn_blocking(move || {
        Command::new(bin)
            .args([
                "benchmark",
                "--stage",
                "all",
                "--server",
                &server_url,
                "--output",
                &sum_arg,
                "--transcript",
                &btr_arg,
            ])
            .output()
            .expect("spawn gorgon benchmark")
    })
    .await
    .unwrap();

    handle.abort();

    assert!(
        bench_out.status.success(),
        "gorgon benchmark failed: stdout={} stderr={}",
        String::from_utf8_lossy(&bench_out.stdout),
        String::from_utf8_lossy(&bench_out.stderr)
    );

    let summary: Value = serde_json::from_str(&fs::read_to_string(&summary_json).unwrap()).unwrap();
    assert_eq!(summary["poc_passed"], true);
    assert_eq!(summary["backend"], "stateful");
    assert_eq!(summary["passed_tasks"], 3);
    assert_eq!(summary["pass_at_1"], 1.0);
    assert_eq!(fs::read_to_string(&bench_jsonl).unwrap().lines().count(), 3);

    // 1 session from `gorgon run` + 3 sessions from `gorgon benchmark` must all be closed via DELETE.
    let st = server_state.lock().unwrap();
    assert_eq!(
        st.deleted_sessions.len(),
        4,
        "expected DELETE /v1/sessions/{{id}} for run + 3 benchmark tasks, got {:?}",
        st.deleted_sessions
    );
    assert!(
        st.sessions.is_empty(),
        "expected no leaked sessions after CLI runs, remaining: {:?}",
        st.sessions.keys().collect::<Vec<_>>()
    );
}

#[test]
fn cli_rejects_invalid_urls_missing_workspace_invalid_flags_and_unknown_suite() {
    let bin = env!("CARGO_BIN_EXE_gorgon");
    let ws = TempDir::new().unwrap();
    let ws_str = ws.path().to_str().unwrap();

    // 1. Invalid --server URL
    let out = Command::new(bin)
        .args([
            "run",
            "--prompt",
            "hi",
            "--workspace",
            ws_str,
            "--server",
            "ftp://invalid-scheme",
        ])
        .output()
        .expect("spawn gorgon");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("http://"));

    // 2. Invalid --openai-url
    let out = Command::new(bin)
        .args([
            "run",
            "--prompt",
            "hi",
            "--workspace",
            ws_str,
            "--openai-url",
            "not-a-url",
        ])
        .output()
        .expect("spawn gorgon");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("http://"));

    // 3. Missing --workspace directory
    let missing_ws = ws.path().join("does-not-exist-dir");
    let out = Command::new(bin)
        .args([
            "run",
            "--prompt",
            "hi",
            "--workspace",
            missing_ws.to_str().unwrap(),
            "--server",
            "http://127.0.0.1:8080",
        ])
        .output()
        .expect("spawn gorgon");
    assert!(!out.status.success());
    assert!(!out.stderr.is_empty());

    // 4. Invalid --planning policy
    let out = Command::new(bin)
        .args([
            "run",
            "--prompt",
            "hi",
            "--workspace",
            ws_str,
            "--planning",
            "bogus_policy",
        ])
        .output()
        .expect("spawn gorgon");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown planning policy"));

    // 5. --max-turns 0 rejected
    let out = Command::new(bin)
        .args([
            "run",
            "--prompt",
            "hi",
            "--workspace",
            ws_str,
            "--max-turns",
            "0",
        ])
        .output()
        .expect("spawn gorgon");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--max-turns"));

    // 6. Unknown benchmark --suite rejected with non-zero exit
    let out = Command::new(bin)
        .args([
            "benchmark",
            "--stage",
            "mvp",
            "--suite",
            "nonexistent-suite",
            "--dry-run",
        ])
        .output()
        .expect("spawn gorgon");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown benchmark suite"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cli_benchmark_exits_nonzero_on_task_failure_and_run_preserves_crlf() {
    let bin = env!("CARGO_BIN_EXE_gorgon").to_string();

    // Loopback server that always responds with "Done." without editing files -> MVP benchmark fails.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let io = TokioIo::new(stream);
                let svc = service_fn(move |req: Request<Incoming>| async move {
                    let method = req.method().clone();
                    let path = req.uri().path().to_string();
                    let _ = req.into_body().collect().await;
                    if method == Method::POST && path == "/v1/sessions" {
                        return Ok::<_, Infallible>(json_resp(
                            StatusCode::CREATED,
                            json!({
                                "session_id": "fail-sess",
                                "supports_rewind": false,
                                "rewind_depth": 1,
                                "evicted_session_ids": []
                            }),
                        ));
                    }
                    if path.ends_with("/stream") {
                        let tok = json!({"token_id": 1, "text": "No edits made.", "index": 0});
                        let done = json!({
                            "session_id": "fail-sess",
                            "generated_tokens": 1,
                            "finish_reason": "stop",
                            "prompt_tokens": 5,
                            "prefill_used": true
                        });
                        let sse =
                            format!("event: token\ndata: {tok}\n\nevent: done\ndata: {done}\n\n");
                        return Ok(sse_resp(sse));
                    }
                    Ok(json_resp(
                        StatusCode::NOT_FOUND,
                        json!({"error": "not found"}),
                    ))
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    let server_url = format!("http://{addr}");
    let bin_bench = bin.clone();
    let bench_out = tokio::task::spawn_blocking(move || {
        Command::new(bin_bench)
            .args([
                "benchmark",
                "--stage",
                "mvp",
                "--limit",
                "1",
                "--server",
                &server_url,
            ])
            .output()
            .expect("spawn gorgon benchmark")
    })
    .await
    .unwrap();
    handle.abort();

    assert_eq!(
        bench_out.status.code(),
        Some(2),
        "expected exit code 2 on failed benchmark, got {:?}: stderr={}",
        bench_out.status.code(),
        String::from_utf8_lossy(&bench_out.stderr)
    );
    let summary: Value = serde_json::from_slice(&bench_out.stdout).unwrap();
    assert_eq!(summary["total_tasks"], 1);
    assert_eq!(summary["passed_tasks"], 0);

    // Verify Windows-style CRLF preservation end-to-end through `gorgon run`.
    let (ok_addr, _ok_state, ok_handle) = spawn_loopback_stateful_server().await;
    let ws_dir = TempDir::new().unwrap();
    fs::write(
        ws_dir.path().join("hello.txt"),
        "line1\r\nhello world\r\nline3\r\n",
    )
    .unwrap();
    let ws_arg = ws_dir.path().to_str().unwrap().to_string();
    let srv_arg = format!("http://{ok_addr}");
    let run_out = tokio::task::spawn_blocking(move || {
        Command::new(bin)
            .args([
                "run",
                "--prompt",
                "Fix hello.txt",
                "--workspace",
                &ws_arg,
                "--server",
                &srv_arg,
                "--planning",
                "none",
            ])
            .output()
            .expect("spawn gorgon run")
    })
    .await
    .unwrap();
    ok_handle.abort();

    assert!(run_out.status.success());
    let updated = fs::read_to_string(ws_dir.path().join("hello.txt")).unwrap();
    assert_eq!(updated, "line1\r\nhello gorgon\r\nline3\r\n");
}

#[test]
fn cli_validates_serve_url_conflicts_timeouts_and_tts_caps() {
    let bin = env!("CARGO_BIN_EXE_gorgon");
    let ws = TempDir::new().unwrap();
    let ws_str = ws.path().to_str().unwrap();

    // 1. Conflicting --serve-url and --server rejected by clap.
    let out = Command::new(bin)
        .args([
            "run",
            "--prompt",
            "hi",
            "--workspace",
            ws_str,
            "--server",
            "http://127.0.0.1:8080",
            "--serve-url",
            "http://127.0.0.1:8081",
        ])
        .output()
        .expect("spawn gorgon");
    assert!(!out.status.success());

    // 2. --tts-candidates 0 rejected.
    let out = Command::new(bin)
        .args([
            "run",
            "--prompt",
            "hi",
            "--workspace",
            ws_str,
            "--tts-candidates",
            "0",
        ])
        .output()
        .expect("spawn gorgon");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("tts candidates"));

    // 3. --tts-candidates 99 exceeds hard cap.
    let out = Command::new(bin)
        .args([
            "run",
            "--prompt",
            "hi",
            "--workspace",
            ws_str,
            "--tts-candidates",
            "99",
        ])
        .output()
        .expect("spawn gorgon");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("max_candidates"));

    // 4. --tts-debug-rounds 9 exceeds hard cap.
    let out = Command::new(bin)
        .args([
            "run",
            "--prompt",
            "hi",
            "--workspace",
            ws_str,
            "--tts-debug-rounds",
            "9",
        ])
        .output()
        .expect("spawn gorgon");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("max_debug_rounds"));

    // 5. --turn-timeout-secs 0 rejected.
    let out = Command::new(bin)
        .args([
            "run",
            "--prompt",
            "hi",
            "--workspace",
            ws_str,
            "--turn-timeout-secs",
            "0",
        ])
        .output()
        .expect("spawn gorgon");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--turn-timeout-secs"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cli_run_with_serve_url_and_tts_candidates_2_succeeds_e2e() {
    let bin = env!("CARGO_BIN_EXE_gorgon").to_string();

    // Minimal OpenAI `/v1/chat/completions` loopback server emitting structured `delta.tool_calls`
    // on turn 1 (`write`) and plain completion on turn 2.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let io = TokioIo::new(stream);
                let svc = service_fn(|req: Request<Incoming>| async move {
                    let body = req
                        .into_body()
                        .collect()
                        .await
                        .map(|b| b.to_bytes())
                        .unwrap_or_default();
                    let val: Value = serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
                    let msg_count = val["messages"].as_array().map(Vec::len).unwrap_or(0);
                    let sse = if msg_count <= 2 {
                        concat!(
                            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c0\",\"function\":{\"name\":\"write\",\"arguments\":\"{\\\"path\\\":\\\"created.txt\\\",\\\"content\\\":\\\"from-serve-tts\\\\n\\\"}\"}}]}}]}\n\n",
                            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
                            "data: [DONE]\n\n"
                        )
                    } else {
                        concat!(
                            "data: {\"choices\":[{\"delta\":{\"content\":\"Created created.txt via S*.\"}}]}\n\n",
                            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                            "data: [DONE]\n\n"
                        )
                    };
                    Ok::<_, Infallible>(sse_resp(sse.to_string()))
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    let ws_dir = TempDir::new().unwrap();
    let ws_arg = ws_dir.path().to_str().unwrap().to_string();
    let serve_url = format!("http://{addr}");
    let out = tokio::task::spawn_blocking(move || {
        Command::new(bin)
            .args([
                "run",
                "--prompt",
                "Create created.txt",
                "--workspace",
                &ws_arg,
                "--serve-url",
                &serve_url,
                "--planning",
                "none",
                "--tts-candidates",
                "2",
                "--tts-debug-rounds",
                "0",
                "--turn-timeout-secs",
                "10",
                "--run-timeout-secs",
                "30",
                "--stream-idle-timeout-secs",
                "10",
            ])
            .output()
            .expect("spawn gorgon run --serve-url --tts-candidates 2")
    })
    .await
    .unwrap();
    handle.abort();

    assert!(
        out.status.success(),
        "gorgon run --serve-url --tts-candidates 2 failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("Created created.txt"));
    assert_eq!(
        fs::read_to_string(ws_dir.path().join("created.txt")).unwrap(),
        "from-serve-tts\n"
    );
}

#[tokio::test]
async fn cli_run_and_repl_forward_effort_and_handle_slash_effort() {
    use std::io::Write;
    use std::process::Stdio;

    let bin = env!("CARGO_BIN_EXE_gorgon");
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen_efforts: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = Arc::clone(&seen_efforts);

    let handle = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let seen = Arc::clone(&seen_clone);
            tokio::spawn(async move {
                let io = TokioIo::new(stream);
                let svc = service_fn(move |req: Request<Incoming>| {
                    let seen = Arc::clone(&seen);
                    async move {
                        let body = req
                            .into_body()
                            .collect()
                            .await
                            .map(|c| c.to_bytes())
                            .unwrap_or_default();
                        let val: Value =
                            serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
                        let effort = val
                            .get("reasoning_effort")
                            .and_then(|v| v.as_str())
                            .map(ToString::to_string);
                        seen.lock().unwrap().push(effort);

                        let sse = concat!(
                            "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK\"},\"finish_reason\":null}]}\n\n",
                            "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                            "data: [DONE]\n\n"
                        );
                        Ok::<_, Infallible>(sse_resp(sse.to_string()))
                    }
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    let ws_dir = TempDir::new().unwrap();
    let ws_arg = ws_dir.path().to_str().unwrap().to_string();
    let serve_url = format!("http://{addr}");

    // 1. `gorgon run --effort low` forwards `"reasoning_effort": "low"`.
    let ws_run = ws_arg.clone();
    let url_run = serve_url.clone();
    let out = tokio::task::spawn_blocking(move || {
        Command::new(bin)
            .args([
                "run",
                "--prompt",
                "Say OK",
                "--workspace",
                &ws_run,
                "--serve-url",
                &url_run,
                "--planning",
                "none",
                "--effort",
                "low",
            ])
            .output()
            .expect("spawn gorgon run --effort low")
    })
    .await
    .unwrap();
    assert!(out.status.success());

    // 2. `gorgon repl` supports `/effort high` mid-session.
    let ws_repl = ws_arg.clone();
    let url_repl = serve_url.clone();
    let repl_out = tokio::task::spawn_blocking(move || {
        let mut child = Command::new(bin)
            .args([
                "repl",
                "--workspace",
                &ws_repl,
                "--serve-url",
                &url_repl,
                "--planning",
                "none",
                "--effort",
                "none",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn gorgon repl");
        {
            let stdin = child.stdin.as_mut().unwrap();
            writeln!(stdin, "/effort").unwrap();
            writeln!(stdin, "/effort bogus").unwrap();
            writeln!(stdin, "/effort high").unwrap();
            writeln!(stdin, "Say OK").unwrap();
            writeln!(stdin, "exit").unwrap();
        }
        child.wait_with_output().unwrap()
    })
    .await
    .unwrap();
    handle.abort();

    assert!(repl_out.status.success());
    let repl_stdout = String::from_utf8_lossy(&repl_out.stdout);
    assert!(repl_stdout.contains("reasoning_effort = none"));
    assert!(repl_stdout.contains("invalid effort 'bogus'"));
    assert!(repl_stdout.contains("reasoning_effort set to high"));

    // 3. Invalid `--effort` on `gorgon run` exits non-zero cleanly.
    let bad_out = Command::new(bin)
        .args([
            "run",
            "--prompt",
            "hi",
            "--workspace",
            &ws_arg,
            "--effort",
            "turbo",
        ])
        .output()
        .expect("spawn gorgon run --effort turbo");
    assert!(!bad_out.status.success());
    assert!(String::from_utf8_lossy(&bad_out.stderr).contains("invalid --effort"));

    let recorded = seen_efforts.lock().unwrap().clone();
    assert_eq!(
        recorded,
        vec![Some("low".to_string()), Some("high".to_string())]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cli_run_with_step_file_and_json_result_emits_structured_envelope() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let turn_counter = Arc::new(AtomicUsize::new(0));
    let counter_srv = Arc::clone(&turn_counter);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let ctr = Arc::clone(&counter_srv);
            tokio::spawn(async move {
                let _ = http1::Builder::new()
                    .serve_connection(
                        TokioIo::new(stream),
                        service_fn(move |req: Request<Incoming>| {
                            let ctr = Arc::clone(&ctr);
                            async move {
                                let _ = req.into_body().collect().await;
                                let n = ctr.fetch_add(1, Ordering::SeqCst);
                                let content = match n % 3 {
                                    0 => r#"<tool_call>{"name":"read","arguments":{"path":"hello.txt"}}</tool_call>"#,
                                    1 => r#"<tool_call>{"name":"edit","arguments":{"path":"hello.txt","old_text":"world","new_text":"gorgon"}}</tool_call>"#,
                                    _ => r#"<tool_call>{"name":"update_plan","arguments":{"step":1,"completed":true}}</tool_call>"#,
                                };
                                let chunk = json!({
                                    "choices": [{
                                        "delta": {"content": content},
                                        "finish_reason": null
                                    }]
                                });
                                let done = json!({
                                    "choices": [{
                                        "delta": {},
                                        "finish_reason": "stop"
                                    }],
                                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
                                });
                                let sse = format!("data: {chunk}\n\ndata: {done}\n\ndata: [DONE]\n\n");
                                Ok::<_, Infallible>(sse_resp(sse))
                            }
                        }),
                    )
                    .await;
            });
        }
    });

    let bin = env!("CARGO_BIN_EXE_gorgon");
    let ws = TempDir::new().unwrap();
    fs::write(ws.path().join("hello.txt"), "hello world\n").unwrap();
    let step_dir = TempDir::new().unwrap();
    let step_path = step_dir.path().join("step.json");
    let pass_cmd: Vec<&str> = if cfg!(windows) {
        vec!["cmd", "/C", "exit 0"]
    } else {
        vec!["sh", "-c", "exit 0"]
    };
    fs::write(
        &step_path,
        json!({
            "goal": "Update hello.txt",
            "steps": ["Replace world with gorgon"],
            "target_files": ["hello.txt"],
            "readonly_files": [],
            "invariants": ["Keep trailing newline"],
            "verify_cmd": pass_cmd,
            "max_turns": 6,
            "allow_test_modification": false
        })
        .to_string(),
    )
    .unwrap();

    let ws_arg = ws.path().to_str().unwrap().to_string();
    let step_arg = step_path.to_str().unwrap().to_string();
    let url = format!("http://{addr}");
    let out = tokio::task::spawn_blocking(move || {
        Command::new(bin)
            .args([
                "run",
                "--step-file",
                &step_arg,
                "--json-result",
                "--workspace",
                &ws_arg,
                "--serve-url",
                &url,
            ])
            .output()
            .expect("spawn gorgon run --step-file")
    })
    .await
    .unwrap();

    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let env: Value = serde_json::from_slice(&out.stdout).expect("valid JSON envelope");
    assert_eq!(env["status"], "DONE");
    assert_eq!(env["plan_progress"]["completed"], 1);
    assert_eq!(env["plan_progress"]["total"], 1);
    assert_eq!(env["touched_files"], json!(["hello.txt"]));
    assert_eq!(env["verify_exit_code"], 0);
    assert_eq!(
        fs::read_to_string(ws.path().join("hello.txt")).unwrap(),
        "hello gorgon\n"
    );

    // Case 2: Failing verify_cmd maps to BLOCKED_TEST_FAIL and exit code 2.
    let ws2 = TempDir::new().unwrap();
    fs::write(ws2.path().join("hello.txt"), "hello world\n").unwrap();
    let fail_step = step_dir.path().join("step_fail.json");
    let fail_cmd: Vec<&str> = if cfg!(windows) {
        vec!["cmd", "/C", "echo boom 1>&2 && exit 1"]
    } else {
        vec!["sh", "-c", "echo boom >&2; exit 1"]
    };
    fs::write(
        &fail_step,
        json!({
            "goal": "Update hello.txt",
            "steps": ["Replace world with gorgon"],
            "target_files": ["hello.txt"],
            "verify_cmd": fail_cmd,
            "max_turns": 6
        })
        .to_string(),
    )
    .unwrap();

    let ws2_arg = ws2.path().to_str().unwrap().to_string();
    let fail_arg = fail_step.to_str().unwrap().to_string();
    let url2 = format!("http://{addr}");
    let out2 = tokio::task::spawn_blocking(move || {
        Command::new(bin)
            .args([
                "run",
                "--step-file",
                &fail_arg,
                "--json-result",
                "--workspace",
                &ws2_arg,
                "--serve-url",
                &url2,
            ])
            .output()
            .expect("spawn gorgon run --step-file fail")
    })
    .await
    .unwrap();
    handle.abort();

    assert_eq!(out2.status.code(), Some(2));
    let env2: Value = serde_json::from_slice(&out2.stdout).expect("valid JSON envelope");
    assert_eq!(env2["status"], "BLOCKED_TEST_FAIL");
    assert_eq!(env2["verify_exit_code"], 1);
    assert!(env2["verify_stderr_tail"]
        .as_str()
        .unwrap()
        .contains("boom"));
}

//! Integration tests for Phase 1 (Google GenAI), Phase 2 (Anthropic Messages),
//! Phase 3 (OpenAI Chat Completions), JSON-constrained decoding, error envelopes,
//! and multi-session concurrent SSE interleaving.

use std::collections::HashMap;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use gorgon_serve::engine::config::ModelConfig;
use gorgon_serve::engine::{
    BurnGorgonEngine, Engine, EngineLogits, EngineState, ReplayBuffer, StateSnapshot,
    VerifyBlockOutput,
};
use gorgon_serve::error::Result;
use gorgon_serve::{
    build_router, SchedulerConfig, SchedulerHandle, ServeTokenizer, SpeculativeConfig,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// Deterministic scripted `Engine` used to test protocol SSE lifecycles (`<think>`,
/// `<tool_call>`, plain text, multi-session interleaving) with exact byte tokens.
struct ScriptedEngine {
    cfg: ModelConfig,
    /// Map from prompt substring -> scripted response bytes (terminated with EOS = 0).
    scripts: HashMap<String, Vec<u32>>,
    default_script: Vec<u32>,
}

impl ScriptedEngine {
    fn new(default_text: &str) -> Self {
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
        let mut default_script: Vec<u32> = default_text.bytes().map(u32::from).collect();
        default_script.push(0); // EOS
        Self {
            cfg,
            scripts: HashMap::new(),
            default_script,
        }
    }

    fn with_script(mut self, needle: &str, response: &str) -> Self {
        let mut seq: Vec<u32> = response.bytes().map(u32::from).collect();
        seq.push(0);
        self.scripts.insert(needle.to_string(), seq);
        self
    }

    fn select_script(&self, prompt_tokens: &[u32]) -> Vec<u32> {
        let prompt_str: String = prompt_tokens
            .iter()
            .map(|&b| (b & 0xFF) as u8 as char)
            .collect();
        for (needle, seq) in &self.scripts {
            if prompt_str.contains(needle) {
                return seq.clone();
            }
        }
        self.default_script.clone()
    }

    fn one_hot_logits(&self, tok: u32) -> EngineLogits {
        let mut v = vec![-10.0f32; self.cfg.vocab_size];
        v[(tok as usize) % self.cfg.vocab_size] = 10.0;
        EngineLogits::from_step_vec(v)
    }
}

impl Engine for ScriptedEngine {
    fn init_state(&self) -> Result<EngineState> {
        Ok(EngineState::empty())
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<(EngineLogits, EngineState)> {
        let seq = self.select_script(tokens);
        let first = seq[0];
        let mut state = self.init_state()?;
        // Store scripted sequence in `engram_token_history` and cursor in `position`.
        {
            let bst = state.as_burn_mut()?;
            bst.engram_token_history = seq;
            bst.position = 1;
        }
        Ok((self.one_hot_logits(first), state))
    }

    fn prefill_with_state(
        &mut self,
        tokens: &[u32],
        state: &mut EngineState,
    ) -> Result<EngineLogits> {
        let (logits, new_st) = self.prefill(tokens)?;
        *state = new_st;
        Ok(logits)
    }

    fn step(&mut self, _token: u32, state: &mut EngineState) -> Result<EngineLogits> {
        let st = state.as_burn_mut()?;
        let idx = st.position;
        let tok = st.engram_token_history.get(idx).copied().unwrap_or(0);
        st.position += 1;
        Ok(self.one_hot_logits(tok))
    }

    fn verify_block(
        &mut self,
        tokens: &[u32],
        state: &mut EngineState,
        _moe_budget: Option<usize>,
    ) -> Result<VerifyBlockOutput> {
        let mut data = Vec::with_capacity(tokens.len() * self.cfg.vocab_size);
        for &t in tokens {
            let l = self.step(t, state)?;
            data.extend_from_slice(l.as_slice());
        }
        let logits = EngineLogits::new(data, tokens.len(), self.cfg.vocab_size);
        let st = state.as_burn()?;
        Ok(VerifyBlockOutput {
            logits,
            replay: ReplayBuffer::empty(st.position.saturating_sub(tokens.len()), tokens.to_vec()),
            max_active_experts: 0,
        })
    }

    fn commit_verify_block(
        &self,
        state: &mut EngineState,
        replay: &ReplayBuffer,
        accepted: usize,
    ) -> Result<()> {
        state.as_burn_mut()?.position = replay.as_burn()?.pre_position + accepted;
        Ok(())
    }

    fn draft_mtp(&self, _state: &EngineState, _last_token: u32, _max_k: usize) -> Result<Vec<u32>> {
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

fn scripted_router(engine: ScriptedEngine) -> axum::Router {
    let tok = ServeTokenizer::byte_fallback(256);
    let handle = SchedulerHandle::spawn(
        Box::new(engine),
        tok,
        SchedulerConfig {
            model_id: "gorgon-v2-test".to_string(),
            cache_entries: 0,
            quantum_tokens: 4,
            speculative: SpeculativeConfig {
                max_k: 0,
                ..Default::default()
            },
        },
    );
    build_router(handle)
}

async fn send_json(app: &axum::Router, uri: &str, payload: Value) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(payload.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

#[tokio::test]
async fn genai_phase1_models_count_tokens_stream_and_thought_signature() {
    let script = "<think>Check file.</think>Reading now.<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"lib.rs\"}}</tool_call>";
    let app = scripted_router(ScriptedEngine::new(script));

    // GET /v1beta/models
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1beta/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["models"][0]["displayName"], "gorgon-v2-test");

    // POST :countTokens with aliased gemini-2.5-pro slug
    let (st, raw) = send_json(
        &app,
        "/v1beta/models/gemini-2.5-pro:countTokens",
        json!({
            "contents": [{ "role": "user", "parts": [{ "text": "hello world" }] }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let cnt: Value = serde_json::from_str(&raw).unwrap();
    assert!(cnt["totalTokens"].as_u64().unwrap() > 0);

    // POST :generateContent with opaque thoughtSignature round-trip
    let (st, raw) = send_json(
        &app,
        "/v1beta/models/gemini-2.5-pro:generateContent",
        json!({
            "systemInstruction": { "parts": [{ "text": "Be concise." }] },
            "contents": [
                { "role": "user", "parts": [{ "text": "Read lib.rs" }] },
                { "role": "model", "parts": [{ "functionCall": { "name": "read_file", "args": {} }, "thoughtSignature": "opaque-sig-123" }] },
                { "role": "user", "parts": [{ "functionResponse": { "name": "read_file", "response": { "ok": true } } }] }
            ],
            "tools": [{ "functionDeclarations": [{ "name": "read_file", "parameters": { "type": "object" } }] }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let gen: Value = serde_json::from_str(&raw).unwrap();
    let parts = gen["candidates"][0]["content"]["parts"].as_array().unwrap();
    assert!(parts
        .iter()
        .any(|p| p["thought"] == true && p["text"] == "Check file."));
    assert!(parts
        .iter()
        .any(|p| p["functionCall"]["name"] == "read_file"
            && p["thoughtSignature"] == "opaque-sig-123"));
    assert_eq!(gen["candidates"][0]["finishReason"], "STOP");
    assert!(gen["usageMetadata"]["totalTokenCount"].as_u64().unwrap() > 0);

    // POST :streamGenerateContent?alt=sse
    let (st, sse_body) = send_json(
        &app,
        "/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
        json!({
            "contents": [{ "role": "user", "parts": [{ "text": "Stream it" }] }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(sse_body.contains("\"thought\":true"));
    assert!(sse_body.contains("\"functionCall\""));
    assert!(sse_body.contains("\"finishReason\":\"STOP\""));

    // Malformed / empty contents -> 400 structured error
    let (st, err_raw) = send_json(
        &app,
        "/v1beta/models/gemini-2.5-pro:generateContent",
        json!({ "contents": [] }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let err_json: Value = serde_json::from_str(&err_raw).unwrap();
    assert_eq!(err_json["error"]["status"], "INVALID_ARGUMENT");
}

#[tokio::test]
async fn genai_json_constrained_decoding_produces_valid_json() {
    let cfg: ModelConfig = serde_json::from_str(
        r#"{
            "d_model": 32,
            "n_layers": 2,
            "d_state": 8,
            "expand": 2,
            "d_conv": 4,
            "head_dim": 16,
            "vocab_size": 256,
            "block_mode": "paired",
            "attn_layers": [1],
            "n_attn_heads": 4,
            "n_kv_heads": 2,
            "n_experts": 4,
            "top_k": 2
        }"#,
    )
    .unwrap();
    let engine = BurnGorgonEngine::new_random_for_test(cfg, 404).unwrap();
    let tok = ServeTokenizer::byte_fallback(256);
    let handle = SchedulerHandle::spawn(
        Box::new(engine),
        tok,
        SchedulerConfig {
            model_id: "gorgon-json".to_string(),
            ..Default::default()
        },
    );
    let app = build_router(handle);

    let (st, raw) = send_json(
        &app,
        "/v1beta/models/gemini-2.5-flash:generateContent",
        json!({
            "contents": [{ "role": "user", "parts": [{ "text": "Return JSON" }] }],
            "generationConfig": {
                "maxOutputTokens": 12,
                "temperature": 0.0,
                "responseMimeType": "application/json",
                "responseSchema": { "type": "object" }
            }
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let v: Value = serde_json::from_str(&raw).unwrap();
    let txt = v["candidates"][0]["content"]["parts"][0]["text"]
        .as_str()
        .unwrap();
    // Output must start with '{' and remain a valid JSON prefix (or complete JSON).
    assert!(
        gorgon_serve::json_mask::is_valid_json_prefix(txt, true),
        "JSON-constrained output violated JSON prefix grammar: {txt:?}"
    );
}

#[tokio::test]
async fn anthropic_phase2_streaming_and_non_streaming_lifecycle() {
    let script = "<think>Plan tool call.</think><tool_call>{\"name\":\"bash\",\"arguments\":{\"cmd\":\"ls\"}}</tool_call>";
    let app = scripted_router(ScriptedEngine::new(script));

    // Streaming SSE lifecycle
    let (st, sse_body) = send_json(
        &app,
        "/v1/messages",
        json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 128,
            "stream": true,
            "system": "You are a coding assistant.",
            "tools": [{ "name": "bash", "input_schema": { "type": "object" } }],
            "messages": [{ "role": "user", "content": "List files" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let idx_start = sse_body.find("event: message_start").unwrap();
    let idx_think = sse_body.find("\"thinking_delta\"").unwrap();
    let idx_tool = sse_body.find("\"input_json_delta\"").unwrap();
    let idx_delta = sse_body.find("\"stop_reason\":\"tool_use\"").unwrap();
    let idx_stop = sse_body.find("event: message_stop").unwrap();
    assert!(
        idx_start < idx_think
            && idx_think < idx_tool
            && idx_tool < idx_delta
            && idx_delta < idx_stop
    );

    // Non-streaming JSON
    let (st, raw) = send_json(
        &app,
        "/v1/messages",
        json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 128,
            "stream": false,
            "messages": [{ "role": "user", "content": "List files" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let msg: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(msg["stop_reason"], "tool_use");
    assert_eq!(msg["content"][0]["type"], "thinking");
    assert_eq!(msg["content"][1]["type"], "tool_use");
    assert_eq!(msg["content"][1]["name"], "bash");

    // 400 error on empty messages
    let (st, err_raw) = send_json(
        &app,
        "/v1/messages",
        json!({ "model": "claude-sonnet-4-5", "messages": [] }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let err: Value = serde_json::from_str(&err_raw).unwrap();
    assert_eq!(err["type"], "error");
}

#[tokio::test]
async fn openai_phase3_streaming_models_and_healthz() {
    let script = "<think>Thinking.</think>Answer.<tool_call>{\"name\":\"grep\",\"arguments\":{\"q\":\"fn\"}}</tool_call>";
    let app = scripted_router(ScriptedEngine::new(script));

    // GET /healthz
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // GET /v1/models
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let models: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(models["data"][0]["id"], "gorgon-v2-test");

    // POST /v1/chat/completions streaming
    let (st, sse_body) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-v2-test",
            "stream": true,
            "messages": [{ "role": "user", "content": "Find fn" }],
            "tools": [{ "type": "function", "function": { "name": "grep", "parameters": {} } }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(sse_body.contains("\"reasoning_content\""));
    assert!(sse_body.contains("\"tool_calls\""));
    assert!(sse_body.contains("\"finish_reason\":\"tool_calls\""));
    assert!(sse_body.contains("data: [DONE]"));

    // 400 error on empty messages
    let (st, err_raw) = send_json(
        &app,
        "/v1/chat/completions",
        json!({ "model": "gorgon-v2-test", "messages": [] }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let err: Value = serde_json::from_str(&err_raw).unwrap();
    assert_eq!(err["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn multi_session_concurrent_sse_interleaving_across_protocols() {
    let engine = ScriptedEngine::new("fallback")
        .with_script("CLIENT_A", "AAAAAAAAAAAAAAAAAAAAAAAA")
        .with_script("CLIENT_B", "BBBBBBBBBBBBBBBBBBBBBBBB");
    let app = scripted_router(engine);

    // Launch two simultaneous streaming SSE requests (GenAI + OpenAI) on the same server.
    let req_a = Request::builder()
        .method("POST")
        .uri("/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "contents": [{ "role": "user", "parts": [{ "text": "CLIENT_A" }] }]
            })
            .to_string(),
        ))
        .unwrap();

    let req_b = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "gorgon-v2-test",
                "stream": true,
                "messages": [{ "role": "user", "content": "CLIENT_B" }]
            })
            .to_string(),
        ))
        .unwrap();

    let (resp_a, resp_b) = tokio::join!(app.clone().oneshot(req_a), app.clone().oneshot(req_b));
    let resp_a = resp_a.unwrap();
    let resp_b = resp_b.unwrap();
    assert_eq!(resp_a.status(), StatusCode::OK);
    assert_eq!(resp_b.status(), StatusCode::OK);

    let mut body_a = resp_a.into_body();
    let mut body_b = resp_b.into_body();
    let mut text_a = String::new();
    let mut text_b = String::new();
    let mut done_a = false;
    let mut done_b = false;

    while !done_a || !done_b {
        tokio::select! {
            frame = body_a.frame(), if !done_a => {
                match frame {
                    Some(Ok(f)) => {
                        if let Some(d) = f.data_ref() {
                            text_a.push_str(&String::from_utf8_lossy(d));
                        }
                    }
                    _ => done_a = true,
                }
            }
            frame = body_b.frame(), if !done_b => {
                match frame {
                    Some(Ok(f)) => {
                        if let Some(d) = f.data_ref() {
                            text_b.push_str(&String::from_utf8_lossy(d));
                        }
                    }
                    _ => done_b = true,
                }
            }
        }
    }

    // Zero cross-contamination across simultaneous streaming clients.
    assert!(text_a.contains("\"text\":\"A\""));
    assert!(!text_a.contains("\"text\":\"B\""));
    assert!(text_b.contains("\"content\":\"B\""));
    assert!(!text_b.contains("\"content\":\"A\""));
    assert!(text_b.contains("data: [DONE]"));
}

#[tokio::test]
async fn protocol_edge_cases_malformed_json_anthropic_ordering_openai_non_stream_and_disconnect() {
    let script = "<think>Reason.</think>Plain text.<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"main.rs\"}}</tool_call>";
    let long_script = "X".repeat(2000);
    let engine = ScriptedEngine::new(script)
        .with_script("LONG_ABORT", &long_script)
        .with_script("FOLLOW_UP", "OK_AFTER_DISCONNECT");
    let app = scripted_router(engine);

    // 1. Malformed JSON payloads return 400 structured errors across all 3 protocols (never 500/panic).
    for (uri, key) in [
        ("/v1beta/models/unknown-alias-99:generateContent", "error"),
        ("/v1/messages", "error"),
        ("/v1/chat/completions", "error"),
    ] {
        let req = Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from("{malformed json"))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "uri={uri}");
        let body: Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert!(body.get(key).is_some(), "missing error envelope for {uri}");
    }

    // 2. Unknown GenAI action returns 404 structured error; unknown model alias on valid action succeeds.
    let (st, _) = send_json(
        &app,
        "/v1beta/models/custom-alias:nonExistentAction",
        json!({ "contents": [{ "role": "user", "parts": [{ "text": "hi" }] }] }),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // 3. Anthropic SSE strict lifecycle ordering across thinking -> text -> tool_use.
    let (st, sse_body) = send_json(
        &app,
        "/v1/messages",
        json!({
            "model": "claude-opus-4",
            "max_tokens": 256,
            "stream": true,
            "messages": [{ "role": "user", "content": "Do work" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let events: Vec<&str> = sse_body
        .lines()
        .filter_map(|l| l.strip_prefix("event: "))
        .collect();
    assert_eq!(events.first().copied(), Some("message_start"));
    assert_eq!(events.last().copied(), Some("message_stop"));
    let starts: Vec<usize> = events
        .iter()
        .enumerate()
        .filter_map(|(i, &e)| (e == "content_block_start").then_some(i))
        .collect();
    let stops: Vec<usize> = events
        .iter()
        .enumerate()
        .filter_map(|(i, &e)| (e == "content_block_stop").then_some(i))
        .collect();
    assert_eq!(starts.len(), 3, "expected thinking, text, tool_use blocks");
    assert_eq!(stops.len(), 3);
    for (s, e) in starts.iter().zip(stops.iter()) {
        assert!(s < e, "content_block_start must precede content_block_stop");
    }
    let idx_msg_delta = events.iter().position(|&e| e == "message_delta").unwrap();
    assert!(*stops.last().unwrap() < idx_msg_delta);

    // 4. OpenAI non-streaming tool calls.
    let (st, raw) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-v2-test",
            "stream": false,
            "messages": [{ "role": "user", "content": "Call tool" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let oai: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(oai["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        oai["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "read_file"
    );
    assert_eq!(oai["choices"][0]["message"]["reasoning_content"], "Reason.");

    // 5. Mid-stream client disconnect aborts cleanly without hanging worker or blocking next request.
    let abort_req = Request::builder()
        .method("POST")
        .uri("/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "contents": [{ "role": "user", "parts": [{ "text": "LONG_ABORT" }] }],
                "generationConfig": { "maxOutputTokens": 2000 }
            })
            .to_string(),
        ))
        .unwrap();
    let abort_resp = app.clone().oneshot(abort_req).await.unwrap();
    assert_eq!(abort_resp.status(), StatusCode::OK);
    let mut abort_body = abort_resp.into_body();
    // Read just one frame, then drop the body to simulate mid-stream client disconnect.
    let first_frame = abort_body.frame().await;
    assert!(first_frame.is_some());
    drop(abort_body);

    // Subsequent request completes promptly and cleanly.
    let (st, follow_raw) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-v2-test",
            "stream": false,
            "messages": [{ "role": "user", "content": "FOLLOW_UP" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let follow: Value = serde_json::from_str(&follow_raw).unwrap();
    assert_eq!(
        follow["choices"][0]["message"]["content"],
        "OK_AFTER_DISCONNECT"
    );
}

#[tokio::test]
async fn protocol_shims_validate_and_honor_reasoning_effort_and_thinking_budget() {
    let engine = ScriptedEngine::new("<think>Short thought.</think>Done.")
        .with_script("BUDGET_TEST", "<think>123456789012345678901234567890")
        .with_script(
            "LOOP_TEST",
            "<think>Repeat line here!\nRepeat line here!\nRepeat line here!\nRepeat line here!\n",
        );
    let app = scripted_router(engine);

    // Invalid reasoning_effort -> 400 across all 3 protocols.
    let (st, _) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-v2-test",
            "reasoning_effort": "invalid_tier",
            "messages": [{ "role": "user", "content": "hi" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _) = send_json(
        &app,
        "/v1/messages",
        json!({
            "model": "gorgon-v2-test",
            "reasoning_effort": "invalid_tier",
            "messages": [{ "role": "user", "content": "hi" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _) = send_json(
        &app,
        "/v1beta/models/gemini-2.5-pro:generateContent",
        json!({
            "contents": [{ "role": "user", "parts": [{ "text": "hi" }] }],
            "generationConfig": { "reasoningEffort": "invalid_tier" }
        }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // Valid reasoning_effort & explicit thinking_budget accepted across OpenAI, Anthropic, GenAI.
    let (st, raw) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-v2-test",
            "stream": false,
            "reasoning_effort": "low",
            "thinking_budget": 6,
            "messages": [{ "role": "user", "content": "BUDGET_TEST" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let oai: Value = serde_json::from_str(&raw).unwrap();
    let reasoning = oai["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .unwrap_or("");
    assert!(
        reasoning.len() <= 8,
        "expected truncated thought before forced </think>, got {reasoning:?}"
    );

    let (st, raw) = send_json(
        &app,
        "/v1/messages",
        json!({
            "model": "gorgon-v2-test",
            "stream": false,
            "thinking": { "type": "enabled", "budget_tokens": 6 },
            "messages": [{ "role": "user", "content": "BUDGET_TEST" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let anth: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(anth["role"], "assistant");

    let (st, raw) = send_json(
        &app,
        "/v1beta/models/gemini-2.5-pro:generateContent",
        json!({
            "contents": [{ "role": "user", "parts": [{ "text": "LOOP_TEST" }] }],
            "generationConfig": { "thinkingConfig": { "thinkingLevel": "high" } }
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let genai: Value = serde_json::from_str(&raw).unwrap();
    assert!(genai["candidates"][0]["content"]["parts"].is_array());

    // Zero-budget (`none` / `disabled` / `thinkingBudget: 0`) masks `<think>` entry across all 3 protocols.
    let (st, raw) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-v2-test",
            "stream": false,
            "reasoning_effort": "none",
            "messages": [{ "role": "user", "content": "hi" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let oai_none: Value = serde_json::from_str(&raw).unwrap();
    assert!(
        oai_none["choices"][0]["message"]
            .get("reasoning_content")
            .is_none(),
        "expected no reasoning_content when reasoning_effort=none, got {oai_none}"
    );

    let (st, raw) = send_json(
        &app,
        "/v1/messages",
        json!({
            "model": "gorgon-v2-test",
            "stream": false,
            "thinking": { "type": "disabled" },
            "reasoning_effort": "high",
            "messages": [{ "role": "user", "content": "hi" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let anth_disabled: Value = serde_json::from_str(&raw).unwrap();
    assert!(
        !anth_disabled["content"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b["type"] == "thinking"),
        "expected no thinking block when thinking.type=disabled, got {anth_disabled}"
    );

    let (st, raw) = send_json(
        &app,
        "/v1beta/models/gemini-2.5-pro:generateContent",
        json!({
            "contents": [{ "role": "user", "parts": [{ "text": "hi" }] }],
            "generationConfig": {
                "reasoningEffort": "high",
                "thinkingConfig": { "thinkingBudget": 0 }
            }
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let genai_zero: Value = serde_json::from_str(&raw).unwrap();
    assert!(
        !genai_zero["candidates"][0]["content"]["parts"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p.get("thought").and_then(Value::as_bool) == Some(true)),
        "expected no thought part when thinkingBudget=0, got {genai_zero}"
    );

    // GenAI explicit `thinkingBudget: -1` overrides `reasoningEffort: "low"` to unbounded.
    let (st, raw) = send_json(
        &app,
        "/v1beta/models/gemini-2.5-pro:generateContent",
        json!({
            "contents": [{ "role": "user", "parts": [{ "text": "BUDGET_TEST" }] }],
            "generationConfig": {
                "reasoningEffort": "low",
                "thinkingConfig": { "thinkingBudget": -1 }
            }
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let genai_unbounded: Value = serde_json::from_str(&raw).unwrap();
    let thought_text = genai_unbounded["candidates"][0]["content"]["parts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p.get("thought").and_then(Value::as_bool) == Some(true))
        .and_then(|p| p["text"].as_str())
        .unwrap_or("");
    assert!(
        thought_text.contains("123456789012345678901234567890"),
        "expected unbounded thought when thinkingBudget=-1, got {thought_text:?}"
    );
}

#[tokio::test]
async fn sampling_bounds_alt_query_healthz_and_default_model_id_hardening() {
    let tok = ServeTokenizer::byte_fallback(256);
    let handle = SchedulerHandle::spawn(
        Box::new(ScriptedEngine::new("OK")),
        tok,
        SchedulerConfig {
            cache_entries: 0,
            speculative: SpeculativeConfig {
                max_k: 0,
                ..Default::default()
            },
            ..Default::default()
        },
    );
    let app = build_router(handle);

    // 1. Default /healthz reports canonical `status: "ok"` and `model: "gorgon-0.1.0"`.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let health: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["model"], "gorgon-0.1.0");

    // 2. Anthropic request omitting `model` defaults to `"gorgon-0.1.0"`.
    let (st, raw) = send_json(
        &app,
        "/v1/messages",
        json!({
            "max_tokens": 16,
            "stream": false,
            "messages": [{ "role": "user", "content": "hi" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let anth: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(anth["model"], "gorgon-0.1.0");

    // 3. Sampling parameter bounds rejected with 400 across OpenAI, Anthropic, and GenAI.
    for payload in [
        json!({ "temperature": -0.5, "messages": [{ "role": "user", "content": "hi" }] }),
        json!({ "top_p": 0.0, "messages": [{ "role": "user", "content": "hi" }] }),
        json!({ "top_p": 1.5, "messages": [{ "role": "user", "content": "hi" }] }),
        json!({ "max_tokens": 0, "messages": [{ "role": "user", "content": "hi" }] }),
        json!({ "max_tokens": 32769, "messages": [{ "role": "user", "content": "hi" }] }),
    ] {
        let (st, raw) = send_json(&app, "/v1/chat/completions", payload.clone()).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "openai payload={payload}");
        let err: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(err["error"]["type"], "invalid_request_error");
    }

    for payload in [
        json!({ "temperature": -0.1, "max_tokens": 16, "messages": [{ "role": "user", "content": "hi" }] }),
        json!({ "top_p": 0.0, "max_tokens": 16, "messages": [{ "role": "user", "content": "hi" }] }),
        json!({ "top_p": 1.1, "max_tokens": 16, "messages": [{ "role": "user", "content": "hi" }] }),
        json!({ "max_tokens": 0, "messages": [{ "role": "user", "content": "hi" }] }),
        json!({ "max_tokens": 40000, "messages": [{ "role": "user", "content": "hi" }] }),
    ] {
        let (st, raw) = send_json(&app, "/v1/messages", payload.clone()).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "anthropic payload={payload}");
        let err: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(err["type"], "error");
        assert_eq!(err["error"]["type"], "invalid_request_error");
    }

    for gen_cfg in [
        json!({ "temperature": -1.0 }),
        json!({ "topP": 0.0 }),
        json!({ "topP": 1.2 }),
        json!({ "maxOutputTokens": 0 }),
        json!({ "maxOutputTokens": 32769 }),
    ] {
        let (st, raw) = send_json(
            &app,
            "/v1beta/models/gorgon-0.1.0:generateContent",
            json!({
                "contents": [{ "role": "user", "parts": [{ "text": "hi" }] }],
                "generationConfig": gen_cfg
            }),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "genai gen_cfg={gen_cfg}");
        let err: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(err["error"]["status"], "INVALID_ARGUMENT");
    }

    // 4. Unsupported `?alt=` on :streamGenerateContent returns 400 INVALID_ARGUMENT.
    for uri in [
        "/v1beta/models/gorgon-0.1.0:streamGenerateContent?alt=json",
        "/v1beta/models/gorgon-0.1.0:streamGenerateContent?alt=xml",
    ] {
        let (st, raw) = send_json(
            &app,
            uri,
            json!({ "contents": [{ "role": "user", "parts": [{ "text": "hi" }] }] }),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "uri={uri}");
        let err: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(err["error"]["status"], "INVALID_ARGUMENT");
    }

    // Omitted `?alt` on :streamGenerateContent still streams SSE 200 OK.
    let (st, sse_body) = send_json(
        &app,
        "/v1beta/models/gorgon-0.1.0:streamGenerateContent",
        json!({ "contents": [{ "role": "user", "parts": [{ "text": "hi" }] }] }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(sse_body.contains("\"finishReason\":\"STOP\""));
}

#[tokio::test]
async fn closed_scheduler_returns_503_across_all_protocols() {
    let closed_handle =
        SchedulerHandle::closed_for_test(ServeTokenizer::byte_fallback(256), "gorgon-0.1.0");
    let app = build_router(closed_handle);

    // OpenAI
    let (st, raw) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-0.1.0",
            "messages": [{ "role": "user", "content": "hi" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    let err: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(err["error"]["type"], "server_error");
    assert_eq!(err["error"]["code"], "service_unavailable");

    // Anthropic
    let (st, raw) = send_json(
        &app,
        "/v1/messages",
        json!({
            "max_tokens": 16,
            "messages": [{ "role": "user", "content": "hi" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    let err: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["type"], "overloaded_error");

    // GenAI :generateContent and :streamGenerateContent
    for uri in [
        "/v1beta/models/gorgon-0.1.0:generateContent",
        "/v1beta/models/gorgon-0.1.0:streamGenerateContent?alt=sse",
    ] {
        let (st, raw) = send_json(
            &app,
            uri,
            json!({ "contents": [{ "role": "user", "parts": [{ "text": "hi" }] }] }),
        )
        .await;
        assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE, "uri={uri}");
        let err: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(err["error"]["code"], 503);
        assert_eq!(err["error"]["status"], "UNAVAILABLE");
    }
}

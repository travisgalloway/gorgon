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

#[tokio::test]
async fn openai_external_harness_multiturn_streaming_and_tool_resolution() {
    let long_edit = format!(
        "<think>Edit parser safely.</think><tool_call>{{\"name\":\"edit_file\",\"arguments\":{{\"path\":\"src/stream_fsm.rs\",\"content\":\"const CLOSE: &str = \\\"</tool_call>\\\"; {}\"}}}}</tool_call>",
        "a".repeat(160)
    );
    let engine = ScriptedEngine::new("fallback")
        .with_script(
            "\"content\":\"wrote src/stream_fsm.rs\",\"name\":\"edit_file\"",
            "Edit verified and tests pass.",
        )
        .with_script("Available tools:", &long_edit)
        .with_script("NO_TOOLS_PROMPT", "No tools injected.");
    let app = scripted_router(engine);

    // Turn 1: OpenCode-style streaming request with max_completion_tokens, stream_options.include_usage,
    // parallel_tool_calls: false, developer role, and literal </tool_call> inside edit arguments.
    let (st, sse_body) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-0.1.0",
            "stream": true,
            "max_completion_tokens": 512,
            "max_tokens": 16,
            "parallel_tool_calls": false,
            "tool_choice": "auto",
            "stop": null,
            "stream_options": { "include_usage": true },
            "tools": [{
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Edit a file",
                    "parameters": { "type": "object" }
                }
            }],
            "messages": [
                { "role": "developer", "content": "You are OpenCode." },
                { "role": "user", "content": "Update stream_fsm.rs", "tool_calls": null }
            ]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(sse_body.contains("data: [DONE]"));

    let data_frames: Vec<Value> = sse_body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    assert!(!data_frames.is_empty());
    assert!(
        data_frames[0]["created"].as_u64().unwrap() > 0,
        "expected real Unix timestamp in created"
    );

    // Reassemble multi-frame delta.tool_calls by index.
    let mut header_seen = false;
    let mut arg_frames = 0usize;
    let mut call_id = String::new();
    let mut call_name = String::new();
    let mut call_args = String::new();
    for frame in &data_frames {
        if let Some(tcs) = frame["choices"]
            .get(0)
            .and_then(|c| c["delta"].get("tool_calls"))
            .and_then(Value::as_array)
        {
            for tc in tcs {
                assert_eq!(tc["index"], 0);
                if tc.get("id").is_some() {
                    header_seen = true;
                    call_id = tc["id"].as_str().unwrap().to_string();
                    assert_eq!(tc["type"], "function");
                    call_name = tc["function"]["name"].as_str().unwrap().to_string();
                    assert_eq!(tc["function"]["arguments"], "");
                } else {
                    arg_frames += 1;
                    call_args.push_str(tc["function"]["arguments"].as_str().unwrap());
                }
            }
        }
    }
    assert!(
        header_seen,
        "expected opening delta.tool_calls header frame"
    );
    assert!(
        arg_frames >= 2,
        "expected >128-byte edit payload to emit multiple argument delta frames, got {arg_frames}"
    );
    assert_eq!(call_name, "edit_file");
    let parsed_args: Value = serde_json::from_str(&call_args).unwrap();
    assert_eq!(parsed_args["path"], "src/stream_fsm.rs");
    assert!(parsed_args["content"]
        .as_str()
        .unwrap()
        .contains("</tool_call>"));

    // Verify finish chunk followed by dedicated trailing choices:[] usage chunk.
    let n = data_frames.len();
    assert_eq!(
        data_frames[n - 2]["choices"][0]["finish_reason"],
        "tool_calls"
    );
    assert_eq!(data_frames[n - 1]["choices"].as_array().unwrap().len(), 0);
    assert!(
        data_frames[n - 1]["usage"]["total_tokens"]
            .as_u64()
            .unwrap()
            > 0
    );

    // Turn 2: Follow-up role: "tool" without name resolves tool_call_id -> "edit_file" in ChatML.
    let (st, raw) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-0.1.0",
            "stream": false,
            "tools": null,
            "messages": [
                { "role": "user", "content": "Update stream_fsm.rs" },
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": call_args
                        }
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": "wrote src/stream_fsm.rs"
                }
            ]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let turn2: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(
        turn2["choices"][0]["message"]["content"],
        "Edit verified and tests pass."
    );

    // Turn 3: tool_choice: "none" suppresses Available tools: in ChatML.
    let (st, raw) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-0.1.0",
            "stream": false,
            "tool_choice": "none",
            "tools": [{
                "type": "function",
                "function": { "name": "edit_file", "parameters": {} }
            }],
            "messages": [{ "role": "user", "content": "NO_TOOLS_PROMPT" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let no_tools: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(
        no_tools["choices"][0]["message"]["content"],
        "No tools injected."
    );
}

#[tokio::test]
async fn anthropic_claude_code_count_tokens_adaptive_thinking_and_array_tool_result() {
    let long_edit = format!(
        "<think>Applying edit.</think><tool_call>{{\"name\":\"edit_file\",\"arguments\":{{\"path\":\"src/lib.rs\",\"patch\":\"{}\"}}}}</tool_call>",
        "x".repeat(180)
    );
    let engine = ScriptedEngine::new(&long_edit).with_script(
        "\"content\":\"[error] syntax error on line 4\",\"name\":\"edit_file\"",
        "Recovered from error and finished.",
    );
    let app = scripted_router(engine);

    // 1. POST /v1/messages/count_tokens (omitting max_tokens like Claude Code does).
    let (st, raw) = send_json(
        &app,
        "/v1/messages/count_tokens",
        json!({
            "model": "claude-sonnet-4-5",
            "system": "You are Claude Code.",
            "tools": [{ "name": "edit_file", "input_schema": { "type": "object" } }],
            "messages": [{ "role": "user", "content": "Edit lib.rs" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let cnt: Value = serde_json::from_str(&raw).unwrap();
    assert!(cnt["input_tokens"].as_u64().unwrap() > 0);

    // 2. Streaming POST /v1/messages with thinking.type = "adaptive", tool_choice, and chunked input_json_delta.
    let (st, sse_body) = send_json(
        &app,
        "/v1/messages",
        json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 512,
            "stream": true,
            "thinking": { "type": "adaptive" },
            "tool_choice": { "type": "auto", "disable_parallel_tool_use": true },
            "stop_sequences": null,
            "tools": [{ "name": "edit_file", "input_schema": { "type": "object" } }],
            "messages": [{ "role": "user", "content": "Edit lib.rs" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let mut partial_chunks = 0usize;
    let mut partial_json = String::new();
    for line in sse_body.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if let Ok(v) = serde_json::from_str::<Value>(data) {
                if v["delta"]["type"] == "input_json_delta" {
                    partial_chunks += 1;
                    partial_json.push_str(v["delta"]["partial_json"].as_str().unwrap());
                }
            }
        }
    }
    assert!(
        partial_chunks >= 2,
        "expected >128-byte tool_use input to emit multiple input_json_delta frames, got {partial_chunks}"
    );
    let parsed_input: Value = serde_json::from_str(&partial_json).unwrap();
    assert_eq!(parsed_input["path"], "src/lib.rs");

    // 3. Multi-turn follow-up with array-encoded tool_result + is_error: true + tool_use_id resolution.
    let (st, raw) = send_json(
        &app,
        "/v1/messages",
        json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 128,
            "stream": false,
            "thinking": { "type": "adaptive" },
            "tools": null,
            "messages": [
                { "role": "user", "content": "Edit lib.rs" },
                {
                    "role": "assistant",
                    "content": [{
                        "type": "tool_use",
                        "id": "toolu_edit_99",
                        "name": "edit_file",
                        "input": { "path": "src/lib.rs" }
                    }]
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "toolu_edit_99",
                        "is_error": true,
                        "content": [{ "type": "text", "text": "syntax error on line 4" }]
                    }]
                }
            ]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let turn2: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(
        turn2["content"][0]["text"],
        "Recovered from error and finished."
    );
}

#[tokio::test]
async fn genai_antigravity_tool_config_null_arrays_and_function_id_roundtrip() {
    let engine = ScriptedEngine::new(
        "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call>",
    )
    .with_script(
        "\"content\":\"{\\\"ok\\\":true}\",\"name\":\"edit_file\"",
        "Verified edit via GenAI.",
    )
    .with_script("Available tools:", "TOOLS_WERE_PRESENT")
    .with_script("SUPPRESS_TOOLS", "TOOLS_SUPPRESSED");
    let app = scripted_router(engine);

    // 1. toolConfig.functionCallingConfig.mode = "NONE" suppresses tool declarations.
    let (st, raw) = send_json(
        &app,
        "/v1beta/models/gemini-2.5-pro:generateContent",
        json!({
            "tools": [{
                "functionDeclarations": [{ "name": "edit_file", "parameters": { "type": "object" } }]
            }],
            "toolConfig": {
                "functionCallingConfig": {
                    "mode": "NONE",
                    "allowedFunctionNames": null
                }
            },
            "generationConfig": { "stopSequences": null },
            "contents": [{ "role": "user", "parts": [{ "text": "SUPPRESS_TOOLS" }] }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let v: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(
        v["candidates"][0]["content"]["parts"][0]["text"],
        "TOOLS_SUPPRESSED"
    );

    // 2. functionCall emits id + thoughtSignature, and follow-up functionResponse with id resolves tool name.
    let (st, raw) = send_json(
        &app,
        "/v1beta/models/gemini-2.5-pro:generateContent",
        json!({
            "tools": null,
            "contents": [{ "role": "user", "parts": [{ "text": "Do edit" }] }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let turn1: Value = serde_json::from_str(&raw).unwrap();
    let fc_part = &turn1["candidates"][0]["content"]["parts"][0];
    let fc_id = fc_part["functionCall"]["id"].as_str().unwrap().to_string();
    let sig = fc_part["thoughtSignature"].as_str().unwrap().to_string();
    assert!(!fc_id.is_empty());

    let (st, raw) = send_json(
        &app,
        "/v1beta/models/gemini-2.5-pro:generateContent",
        json!({
            "tools": null,
            "contents": [
                { "role": "user", "parts": [{ "text": "Do edit" }] },
                {
                    "role": "model",
                    "parts": [{
                        "functionCall": { "id": fc_id, "name": "edit_file", "args": { "path": "a.rs" } },
                        "thoughtSignature": sig
                    }]
                },
                {
                    "role": "user",
                    "parts": [{
                        "functionResponse": { "id": fc_id, "response": { "ok": true } }
                    }]
                }
            ]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let turn2: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(
        turn2["candidates"][0]["content"]["parts"][0]["text"],
        "Verified edit via GenAI."
    );
}

#[tokio::test]
async fn adversarial_utf8_multibyte_streaming_and_128_byte_tool_arg_frames() {
    // Position 3-byte CJK and 4-byte emoji right across the 128-byte tool argument frame boundary.
    let pad = "p".repeat(105);
    let script = format!(
        "<think>推論🚀</think>完了🦀<tool_call>{{\"name\":\"edit_file\",\"arguments\":{{\"path\":\"src/i18n.rs\",\"content\":\"{pad}日本語🚀🦀end\"}}}}</tool_call>"
    );
    let app = scripted_router(ScriptedEngine::new(&script));

    // 1. OpenAI streaming: multi-frame delta.tool_calls with multi-byte UTF-8 straddling 128 bytes.
    let (st, sse_body) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-0.1.0",
            "stream": true,
            "messages": [{ "role": "user", "content": "Edit i18n.rs" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(!sse_body.contains('\u{FFFD}'));
    let mut oai_args = String::new();
    let mut oai_arg_frames = 0usize;
    let mut oai_text = String::new();
    let mut oai_thought = String::new();
    for line in sse_body.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            let v: Value = serde_json::from_str(data).unwrap();
            let delta = &v["choices"][0]["delta"];
            if let Some(t) = delta.get("reasoning_content").and_then(Value::as_str) {
                oai_thought.push_str(t);
            }
            if let Some(t) = delta.get("content").and_then(Value::as_str) {
                oai_text.push_str(t);
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    if tc.get("id").is_none() {
                        oai_arg_frames += 1;
                        oai_args.push_str(tc["function"]["arguments"].as_str().unwrap());
                    }
                }
            }
        }
    }
    assert_eq!(oai_thought, "推論🚀");
    assert_eq!(oai_text, "完了🦀");
    assert!(oai_arg_frames >= 2);
    let parsed_oai: Value = serde_json::from_str(&oai_args).unwrap();
    assert_eq!(parsed_oai["content"], format!("{pad}日本語🚀🦀end"));

    // 2. Anthropic streaming: multi-frame input_json_delta with multi-byte UTF-8 straddling 128 bytes.
    let (st, anth_sse) = send_json(
        &app,
        "/v1/messages",
        json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 512,
            "stream": true,
            "messages": [{ "role": "user", "content": "Edit i18n.rs" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(!anth_sse.contains('\u{FFFD}'));
    let mut anth_args = String::new();
    let mut anth_arg_frames = 0usize;
    for line in anth_sse.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if let Ok(v) = serde_json::from_str::<Value>(data) {
                if v["delta"]["type"] == "input_json_delta" {
                    anth_arg_frames += 1;
                    anth_args.push_str(v["delta"]["partial_json"].as_str().unwrap());
                }
            }
        }
    }
    assert!(anth_arg_frames >= 2);
    let parsed_anth: Value = serde_json::from_str(&anth_args).unwrap();
    assert_eq!(parsed_anth["content"], format!("{pad}日本語🚀🦀end"));
}

#[tokio::test]
async fn adversarial_parallel_tool_calls_and_tool_choice_none_consistency() {
    let two_calls = concat!(
        "Checking files.",
        "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call>",
        "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"b.rs\"}}</tool_call>"
    );
    let app = scripted_router(ScriptedEngine::new(two_calls));

    // 1. OpenAI parallel_tool_calls: true (default) -> indices 0 and 1 in streaming, 2 calls in non-streaming.
    let (st, sse_body) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-0.1.0",
            "stream": true,
            "tools": [{ "type": "function", "function": { "name": "read_file", "parameters": {} } }],
            "messages": [{ "role": "user", "content": "Read both" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let mut header_indices = Vec::new();
    for line in sse_body.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            let v: Value = serde_json::from_str(data).unwrap();
            if let Some(tcs) = v["choices"][0]["delta"]
                .get("tool_calls")
                .and_then(Value::as_array)
            {
                for tc in tcs {
                    if tc.get("id").is_some() {
                        header_indices.push(tc["index"].as_u64().unwrap());
                    }
                }
            }
        }
    }
    assert_eq!(header_indices, vec![0, 1]);

    // 2. OpenAI parallel_tool_calls: false -> capped to 1 tool call (index 0) in both streaming and non-streaming.
    let (st, sse_single) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-0.1.0",
            "stream": true,
            "parallel_tool_calls": false,
            "tools": [{ "type": "function", "function": { "name": "read_file", "parameters": {} } }],
            "messages": [{ "role": "user", "content": "Read one" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let mut single_indices = Vec::new();
    for line in sse_single.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            let v: Value = serde_json::from_str(data).unwrap();
            if let Some(tcs) = v["choices"][0]["delta"]
                .get("tool_calls")
                .and_then(Value::as_array)
            {
                for tc in tcs {
                    if tc.get("id").is_some() {
                        single_indices.push(tc["index"].as_u64().unwrap());
                    }
                }
            }
        }
    }
    assert_eq!(single_indices, vec![0]);

    let (st, raw_single) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-0.1.0",
            "stream": false,
            "parallel_tool_calls": false,
            "tools": [{ "type": "function", "function": { "name": "read_file", "parameters": {} } }],
            "messages": [{ "role": "user", "content": "Read one" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let oai_single: Value = serde_json::from_str(&raw_single).unwrap();
    assert_eq!(
        oai_single["choices"][0]["message"]["tool_calls"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    // 3. Anthropic disable_parallel_tool_use: true -> capped to 1 tool_use block in streaming & non-streaming.
    let (st, anth_sse_single) = send_json(
        &app,
        "/v1/messages",
        json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 256,
            "stream": true,
            "tool_choice": { "type": "auto", "disable_parallel_tool_use": true },
            "tools": [{ "name": "read_file", "input_schema": { "type": "object" } }],
            "messages": [{ "role": "user", "content": "Read one" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let tool_use_starts = anth_sse_single.matches("\"type\":\"tool_use\"").count();
    assert_eq!(tool_use_starts, 1);

    let (st, anth_raw_single) = send_json(
        &app,
        "/v1/messages",
        json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 256,
            "stream": false,
            "tool_choice": { "type": "auto", "disable_parallel_tool_use": true },
            "tools": [{ "name": "read_file", "input_schema": { "type": "object" } }],
            "messages": [{ "role": "user", "content": "Read one" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let anth_single: Value = serde_json::from_str(&anth_raw_single).unwrap();
    let anth_tool_count = anth_single["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|b| b["type"] == "tool_use")
        .count();
    assert_eq!(anth_tool_count, 1);

    // 4. tool_choice: "none" suppresses tool calls in BOTH streaming and non-streaming across all 3 protocols.
    let (st, oai_none_sse) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-0.1.0",
            "stream": true,
            "tool_choice": "none",
            "tools": [{ "type": "function", "function": { "name": "read_file", "parameters": {} } }],
            "messages": [{ "role": "user", "content": "Answer in text only" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(!oai_none_sse.contains("\"tool_calls\""));
    assert!(oai_none_sse.contains("\"finish_reason\":\"stop\""));

    let (st, oai_none_raw) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-0.1.0",
            "stream": false,
            "tool_choice": "none",
            "tools": [{ "type": "function", "function": { "name": "read_file", "parameters": {} } }],
            "messages": [{ "role": "user", "content": "Answer in text only" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let oai_none: Value = serde_json::from_str(&oai_none_raw).unwrap();
    assert!(oai_none["choices"][0]["message"]
        .get("tool_calls")
        .is_none());
    assert_eq!(oai_none["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        oai_none["choices"][0]["message"]["content"],
        "Checking files."
    );

    let (st, anth_none_sse) = send_json(
        &app,
        "/v1/messages",
        json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 256,
            "stream": true,
            "tool_choice": { "type": "none" },
            "tools": [{ "name": "read_file", "input_schema": { "type": "object" } }],
            "messages": [{ "role": "user", "content": "Answer in text only" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(!anth_none_sse.contains("\"type\":\"tool_use\""));
    assert!(anth_none_sse.contains("\"stop_reason\":\"end_turn\""));

    let (st, anth_none_raw) = send_json(
        &app,
        "/v1/messages",
        json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 256,
            "stream": false,
            "tool_choice": { "type": "none" },
            "tools": [{ "name": "read_file", "input_schema": { "type": "object" } }],
            "messages": [{ "role": "user", "content": "Answer in text only" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let anth_none: Value = serde_json::from_str(&anth_none_raw).unwrap();
    assert_eq!(anth_none["stop_reason"], "end_turn");
    assert!(!anth_none["content"]
        .as_array()
        .unwrap()
        .iter()
        .any(|b| b["type"] == "tool_use"));

    let (st, genai_none_sse) = send_json(
        &app,
        "/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
        json!({
            "tools": [{ "functionDeclarations": [{ "name": "read_file", "parameters": {} }] }],
            "toolConfig": { "functionCallingConfig": { "mode": "NONE" } },
            "contents": [{ "role": "user", "parts": [{ "text": "Answer in text only" }] }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(!genai_none_sse.contains("\"functionCall\""));
    assert!(genai_none_sse.contains("\"finishReason\":\"STOP\""));

    let (st, genai_none_raw) = send_json(
        &app,
        "/v1beta/models/gemini-2.5-pro:generateContent",
        json!({
            "tools": [{ "functionDeclarations": [{ "name": "read_file", "parameters": {} }] }],
            "toolConfig": { "functionCallingConfig": { "mode": "NONE" } },
            "contents": [{ "role": "user", "parts": [{ "text": "Answer in text only" }] }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let genai_none: Value = serde_json::from_str(&genai_none_raw).unwrap();
    assert!(!genai_none["candidates"][0]["content"]["parts"]
        .as_array()
        .unwrap()
        .iter()
        .any(|p| p.get("functionCall").is_some()));
}

#[tokio::test]
async fn adversarial_anthropic_count_tokens_with_system_array_tools_and_array_tool_result() {
    let app = scripted_router(ScriptedEngine::new("OK"));

    let rich_payload = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": null,
        "system": [
            { "type": "text", "text": "You are Claude Code.", "cache_control": { "type": "ephemeral" } },
            { "type": "text", "text": "Follow repository conventions." }
        ],
        "tools": [{
            "name": "edit_file",
            "description": "Edit a workspace file",
            "input_schema": {
                "type": "object",
                "properties": { "path": { "type": "string" } }
            }
        }],
        "messages": [
            { "role": "user", "content": "Inspect main.rs" },
            {
                "role": "assistant",
                "content": [{
                    "type": "tool_use",
                    "id": "toolu_cnt_1",
                    "name": "edit_file",
                    "input": { "path": "src/main.rs" }
                }]
            },
            {
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": "toolu_cnt_1",
                    "is_error": true,
                    "content": [
                        { "type": "text", "text": "line 1 error" },
                        { "type": "text", "text": "line 2 context" }
                    ]
                }]
            }
        ]
    });

    let (st, cnt_raw) = send_json(&app, "/v1/messages/count_tokens", rich_payload.clone()).await;
    assert_eq!(st, StatusCode::OK);
    let cnt: Value = serde_json::from_str(&cnt_raw).unwrap();
    let rich_tokens = cnt["input_tokens"].as_u64().unwrap();

    // Must match POST /v1/messages usage.input_tokens identically.
    let (st, msg_raw) = send_json(&app, "/v1/messages", rich_payload).await;
    assert_eq!(st, StatusCode::OK);
    let msg: Value = serde_json::from_str(&msg_raw).unwrap();
    assert_eq!(msg["usage"]["input_tokens"].as_u64().unwrap(), rich_tokens);

    // Strictly larger than a minimal user-only request.
    let (st, small_raw) = send_json(
        &app,
        "/v1/messages/count_tokens",
        json!({
            "model": "claude-sonnet-4-5",
            "messages": [{ "role": "user", "content": "Inspect main.rs" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let small: Value = serde_json::from_str(&small_raw).unwrap();
    assert!(rich_tokens > small["input_tokens"].as_u64().unwrap());
}

#[tokio::test]
async fn allowed_tool_policy_gates_disallowed_tool_calls_across_all_adapters() {
    let mixed_calls = concat!(
        "Working.",
        "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call>",
        "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"b.rs\"}}</tool_call>"
    );
    let app = scripted_router(ScriptedEngine::new(mixed_calls));

    // 1. OpenAI: named function tool_choice allows only edit_file (streaming + non-streaming).
    for stream in [false, true] {
        let (st, body) = send_json(
            &app,
            "/v1/chat/completions",
            json!({
                "model": "gorgon-0.1.0",
                "stream": stream,
                "tool_choice": { "type": "function", "function": { "name": "edit_file" } },
                "tools": [
                    { "type": "function", "function": { "name": "read_file", "parameters": {} } },
                    { "type": "function", "function": { "name": "edit_file", "parameters": {} } }
                ],
                "messages": [{ "role": "user", "content": "Edit b.rs" }]
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(!body.contains("\"read_file\""));
        assert!(body.contains("\"edit_file\""));
    }

    // OpenAI rejects object tool_choice missing `"type": "function"`.
    let (st, _) = send_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gorgon-0.1.0",
            "tool_choice": { "function": { "name": "edit_file" } },
            "messages": [{ "role": "user", "content": "Edit b.rs" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // 2. Anthropic: tool_choice type="tool" allows only edit_file (streaming + non-streaming).
    for stream in [false, true] {
        let (st, body) = send_json(
            &app,
            "/v1/messages",
            json!({
                "model": "claude-sonnet-4-5",
                "max_tokens": 256,
                "stream": stream,
                "tool_choice": { "type": "tool", "name": "edit_file" },
                "tools": [
                    { "name": "read_file", "input_schema": { "type": "object" } },
                    { "name": "edit_file", "input_schema": { "type": "object" } }
                ],
                "messages": [{ "role": "user", "content": "Edit b.rs" }]
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(!body.contains("\"read_file\""));
        assert!(body.contains("\"edit_file\""));
    }

    // 3. GenAI: allowedFunctionNames gates disallowed tool calls (streaming + non-streaming),
    //    accepts MODE_UNSPECIFIED, and accepts explicit `"name": null` on functionResponse.
    for path in [
        "/v1beta/models/gemini-2.5-pro:generateContent",
        "/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
    ] {
        let (st, body) = send_json(
            &app,
            path,
            json!({
                "tools": [{
                    "functionDeclarations": [
                        { "name": "read_file", "parameters": {} },
                        { "name": "edit_file", "parameters": {} }
                    ]
                }],
                "toolConfig": {
                    "functionCallingConfig": {
                        "mode": "MODE_UNSPECIFIED",
                        "allowedFunctionNames": ["edit_file"]
                    }
                },
                "contents": [
                    {
                        "role": "model",
                        "parts": [{
                            "functionCall": { "id": "fc_1", "name": "read_file", "args": {} }
                        }]
                    },
                    {
                        "role": "user",
                        "parts": [{
                            "functionResponse": { "id": "fc_1", "name": null, "response": { "ok": true } }
                        }]
                    }
                ]
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(!body.contains("\"read_file\""));
        assert!(body.contains("\"edit_file\""));
    }
}

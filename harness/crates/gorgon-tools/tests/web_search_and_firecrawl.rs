//! Hermetic integration tests for pluggable `SearchProvider`s (`BraveSearchClient`,
//! `GeminiAgentSearchClient` / `VertexAISearchClient`), `FirecrawlClient`
//! (`scrape_url`, `map_site`, `extract_structured`), SSRF validation, and `WebToolRegistry`.
//!
//! Uses a local `axum` + `tokio::net::TcpListener` mock server — zero external network calls.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::routing::{get, post};
use axum::{Json, Router};
use gorgon_tools::{
    all_web_tool_descriptors, create_search_provider, validate_public_http_url,
    web_search_tool_descriptor, BraveSearchClient, ExtractStructuredRequest, FirecrawlClient,
    GeminiAgentSearchClient, MapSiteRequest, ScrapeUrlRequest, SearchProvider, ToolError,
    VertexAISearchClient, VertexAISearchConfig, WebToolRegistry,
};
use serde_json::{json, Value};
use tokio::net::TcpListener;

#[derive(Default)]
struct MockServerState {
    brave_hits: AtomicUsize,
    vertex_hits: AtomicUsize,
    firecrawl_hits: AtomicUsize,
}

async fn start_mock_server() -> (String, Arc<MockServerState>) {
    let state = Arc::new(MockServerState::default());

    let app = Router::new()
        .route("/brave/search", get(handle_brave_search))
        .route("/brave/error401", get(handle_status_401))
        .route("/brave/error429", get(handle_status_429))
        .route("/brave/badjson", get(handle_bad_json))
        .route(
            "/v1/projects/{project}/locations/{location}/collections/{collection}/dataStores/{ds}/servingConfigs/{cfg}",
            post(handle_vertex_search),
        )
        .route(
            "/v1/projects/{project}/locations/{location}/collections/{collection}/engines/{engine}/servingConfigs/{cfg}",
            post(handle_vertex_search),
        )
        .route("/v1/scrape", post(handle_firecrawl_scrape))
        .route("/v1/map", post(handle_firecrawl_map))
        .route("/v1/extract", post(handle_firecrawl_extract))
        .with_state(Arc::clone(&state));

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral localhost port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve mock app");
    });

    (format!("http://{addr}"), state)
}

async fn handle_brave_search(
    State(state): State<Arc<MockServerState>>,
    headers: HeaderMap,
    Query(params): Query<HashMap<String, String>>,
) -> (StatusCode, Json<Value>) {
    state.brave_hits.fetch_add(1, Ordering::SeqCst);
    let token = headers
        .get("x-subscription-token")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    if token != "brave-test-secret" {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "bad key" })),
        );
    }

    let q = params.get("q").cloned().unwrap_or_default();
    let count: usize = params
        .get("count")
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);

    let long_desc = format!("<b>Rust</b> &amp; Tokio &mdash; {}", "x".repeat(400));
    let mut results = vec![
        json!({
            "title": "  <i>Tokio</i> &amp; Async   Docs ",
            "url": "https://tokio.rs/docs",
            "description": long_desc,
        }),
        json!({
            "title": format!("Result for {q}"),
            "url": "https://doc.rust-lang.org/std/",
            "snippet": "Standard library   reference &lt;std&gt;",
        }),
    ];
    results.truncate(count);

    (
        StatusCode::OK,
        Json(json!({
            "web": { "results": results }
        })),
    )
}

async fn handle_status_401() -> (StatusCode, Json<Value>) {
    (
        StatusCode::UNAUTHORIZED,
        Json(json!({ "error": "unauthorized" })),
    )
}

async fn handle_status_429() -> (StatusCode, Json<Value>) {
    (
        StatusCode::TOO_MANY_REQUESTS,
        Json(json!({ "error": "rate limited" })),
    )
}

async fn handle_bad_json() -> (StatusCode, &'static str) {
    (StatusCode::OK, "<<<not-json>>>")
}

async fn handle_vertex_search(
    State(state): State<Arc<MockServerState>>,
    Path((_, _, _, _, cfg)): Path<(String, String, String, String, String)>,
    headers: HeaderMap,
    Query(params): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    state.vertex_hits.fetch_add(1, Ordering::SeqCst);
    if !cfg.ends_with(":search") {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "expected :search suffix" })),
        );
    }

    let bearer_ok = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v == "Bearer vertex-bearer-token" || v == "Bearer dynamic-provider-token");
    let key_ok = params
        .get("key")
        .is_some_and(|k| k == "vertex-secret-api-key");

    if !bearer_ok && !key_ok {
        return (StatusCode::FORBIDDEN, Json(json!({ "error": "forbidden" })));
    }

    let query = body
        .get("query")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    if query == "trigger-429" {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({ "error": "quota exceeded" })),
        );
    }

    (
        StatusCode::OK,
        Json(json!({
            "results": [
                {
                    "document": {
                        "name": "projects/p/documents/1",
                        "derivedStructData": {
                            "title": "<b>Discovery</b> Engine &amp; Search",
                            "link": "https://cloud.google.com/generative-ai-app-builder/docs",
                            "snippets": [
                                { "snippet": "Use <b>Discovery Engine</b> v1 for grounded search." }
                            ]
                        }
                    }
                },
                {
                    "document": {
                        "name": "projects/p/documents/2",
                        "derivedStructData": {
                            "title": "Extractive Answer Doc",
                            "url": "https://example.com/extractive",
                            "extractive_answers": [
                                { "content": "Extracted answer content for query." }
                            ]
                        }
                    }
                },
                {
                    "document": {
                        "name": "projects/p/documents/3",
                        "structData": {
                            "title": "StructData Fallback",
                            "url": "https://example.com/struct",
                            "description": "Fallback structData description"
                        }
                    }
                }
            ],
            "summary": {
                "summaryText": format!("Grounded summary for <b>{query}</b>.")
            }
        })),
    )
}

async fn handle_firecrawl_scrape(
    State(state): State<Arc<MockServerState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    state.firecrawl_hits.fetch_add(1, Ordering::SeqCst);
    let auth = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    if auth != "Bearer fc-test-key" {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "success": false, "error": "invalid firecrawl token" })),
        );
    }

    let url = body.get("url").and_then(|v| v.as_str()).unwrap_or_default();
    if url.contains("fail-upstream") {
        return (
            StatusCode::OK,
            Json(json!({ "success": false, "error": "upstream render failed" })),
        );
    }

    let markdown = format!("# Docs for {url}\n\n{}", "A".repeat(200));
    let html = format!("<h1>Docs for {url}</h1>");
    (
        StatusCode::OK,
        Json(json!({
            "success": true,
            "data": {
                "markdown": markdown,
                "html": html,
                "links": ["https://example.com/a", { "url": "https://example.com/b" }],
                "metadata": { "title": "Example Docs", "statusCode": 200 }
            }
        })),
    )
}

async fn handle_firecrawl_map(
    State(state): State<Arc<MockServerState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    state.firecrawl_hits.fetch_add(1, Ordering::SeqCst);
    let auth = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    if auth != "Bearer fc-test-key" {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "success": false, "error": "unauthorized" })),
        );
    }

    let search = body.get("search").and_then(|v| v.as_str()).unwrap_or("");
    let links = vec![
        json!(format!("https://example.com/docs/{search}/1")),
        json!({ "url": format!("https://example.com/docs/{search}/2") }),
        json!(format!("https://example.com/docs/{search}/3")),
        json!(format!("https://example.com/docs/{search}/4")),
    ];

    (
        StatusCode::OK,
        Json(json!({ "success": true, "links": links })),
    )
}

async fn handle_firecrawl_extract(
    State(state): State<Arc<MockServerState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    state.firecrawl_hits.fetch_add(1, Ordering::SeqCst);
    let auth = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    if auth != "Bearer fc-test-key" {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "success": false, "error": "unauthorized" })),
        );
    }

    let url = body
        .get("urls")
        .and_then(|u| u.as_array())
        .and_then(|a| a.first())
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    let prompt = body.get("prompt").and_then(|v| v.as_str()).unwrap_or("");

    (
        StatusCode::OK,
        Json(json!({
            "success": true,
            "data": {
                "source_url": url,
                "prompt_used": prompt,
                "title": "Gorgon Release Notes",
                "version": "0.1.0",
                "details": "D".repeat(120)
            }
        })),
    )
}

#[tokio::test]
async fn brave_search_parses_sanitizes_caches_and_handles_errors() {
    let (base, state) = start_mock_server().await;
    let client = BraveSearchClient::new(
        "brave-test-secret",
        format!("{base}/brave/search"),
        Duration::from_secs(5),
    );
    assert!(client.is_configured());
    assert_eq!(client.provider_name(), "brave");

    // 1. Happy path: HTML stripped, entities unescaped, snippet capped at 300 chars
    let res = client.search("tokio async", 5).await;
    assert!(res.is_success(), "unexpected error: {:?}", res.error);
    assert!(!res.cached);
    assert_eq!(res.records.len(), 2);
    assert_eq!(res.records[0].title, "Tokio & Async Docs");
    assert_eq!(res.records[0].url, "https://tokio.rs/docs");
    assert!(res.records[0].snippet.chars().count() <= 300);
    assert!(res.records[0].snippet.ends_with("..."));
    assert_eq!(res.records[1].snippet, "Standard library reference <std>");
    assert_eq!(state.brave_hits.load(Ordering::SeqCst), 1);
    assert_eq!(client.cache_size(), 1);

    // 2. Cache hit (case-insensitive) does not hit network
    let cached = client.search("TOKIO ASYNC", 5).await;
    assert!(cached.is_success());
    assert!(cached.cached);
    assert_eq!(cached.records, res.records);
    assert_eq!(state.brave_hits.load(Ordering::SeqCst), 1);

    client.clear_cache();
    assert_eq!(client.cache_size(), 0);

    // 3. Empty query error
    let empty = client.search("   ", 5).await;
    assert!(!empty.is_success());
    assert!(empty.error.unwrap().contains("cannot be empty"));

    // 4. Missing API key error (zero network hit)
    let unconfigured =
        BraveSearchClient::new("", format!("{base}/brave/search"), Duration::from_secs(5));
    assert!(!unconfigured.is_configured());
    let no_key = unconfigured.search("rust", 5).await;
    assert!(!no_key.is_success());
    assert!(no_key.error.unwrap().contains("BRAVE_API_KEY"));

    // 5. HTTP 401, 429, and invalid JSON
    let c401 = BraveSearchClient::new(
        "secret-401",
        format!("{base}/brave/error401"),
        Duration::from_secs(5),
    );
    let r401 = c401.search("rust", 5).await;
    assert!(!r401.is_success());
    let e401 = r401.error.unwrap();
    assert!(e401.contains("401"));
    assert!(!e401.contains("secret-401"));

    let c429 = BraveSearchClient::new(
        "secret-429",
        format!("{base}/brave/error429"),
        Duration::from_secs(5),
    );
    let r429 = c429.search("rust", 5).await;
    assert!(!r429.is_success());
    assert!(r429.error.unwrap().contains("429"));

    let cbad = BraveSearchClient::new(
        "secret-bad",
        format!("{base}/brave/badjson"),
        Duration::from_secs(5),
    );
    let rbad = cbad.search("rust", 5).await;
    assert!(!rbad.is_success());
    assert!(rbad.error.unwrap().contains("Failed to decode"));
}

#[tokio::test]
async fn vertex_ai_search_builds_urls_authenticates_and_distills_responses() {
    let (base, state) = start_mock_server().await;

    // 1. Global & regional URL building (data_store_id vs engine_id)
    let global_ds = VertexAISearchClient::new(VertexAISearchConfig {
        project_id: "my-proj".to_string(),
        location: "global".to_string(),
        collection: "default_collection".to_string(),
        data_store_id: Some("docs-store".to_string()),
        engine_id: None,
        serving_config: "default_search".to_string(),
        access_token: Some("tok".to_string()),
        api_key: None,
        token_provider: None,
        base_url_override: None,
        timeout: Duration::from_secs(5),
        include_summary: true,
    });
    assert_eq!(
        global_ds.build_endpoint_url().unwrap(),
        "https://discoveryengine.googleapis.com/v1/projects/my-proj/locations/global/collections/default_collection/dataStores/docs-store/servingConfigs/default_search:search"
    );

    let regional_engine = GeminiAgentSearchClient::new(VertexAISearchConfig {
        project_id: "my-proj".to_string(),
        location: "eu".to_string(),
        collection: "default_collection".to_string(),
        data_store_id: None,
        engine_id: Some("agent-engine".to_string()),
        serving_config: "default_search".to_string(),
        access_token: Some("tok".to_string()),
        api_key: None,
        token_provider: None,
        base_url_override: None,
        timeout: Duration::from_secs(5),
        include_summary: true,
    });
    assert_eq!(
        regional_engine.build_endpoint_url().unwrap(),
        "https://eu-discoveryengine.googleapis.com/v1/projects/my-proj/locations/eu/collections/default_collection/engines/agent-engine/servingConfigs/default_search:search"
    );

    // 2. Reject missing target identifier and path traversal
    let missing_target = VertexAISearchClient::new(VertexAISearchConfig {
        project_id: "my-proj".to_string(),
        location: "global".to_string(),
        collection: "default_collection".to_string(),
        data_store_id: None,
        engine_id: None,
        serving_config: "default_search".to_string(),
        access_token: Some("tok".to_string()),
        api_key: None,
        token_provider: None,
        base_url_override: None,
        timeout: Duration::from_secs(5),
        include_summary: true,
    });
    assert!(missing_target.build_endpoint_url().is_err());

    let traversal = VertexAISearchClient::new(VertexAISearchConfig {
        project_id: "..".to_string(),
        location: "global".to_string(),
        collection: "default_collection".to_string(),
        data_store_id: Some("ds".to_string()),
        engine_id: None,
        serving_config: "default_search".to_string(),
        access_token: Some("tok".to_string()),
        api_key: None,
        token_provider: None,
        base_url_override: None,
        timeout: Duration::from_secs(5),
        include_summary: true,
    });
    assert!(traversal.build_endpoint_url().is_err());

    // 3. Bearer auth via injectable token_provider + distillation + summary
    let bearer_client = VertexAISearchClient::new(VertexAISearchConfig {
        project_id: "gorgon-proj".to_string(),
        location: "global".to_string(),
        collection: "default_collection".to_string(),
        data_store_id: Some("code-docs".to_string()),
        engine_id: None,
        serving_config: "default_search".to_string(),
        access_token: None,
        api_key: None,
        token_provider: Some(Arc::new(|| Ok(Some("dynamic-provider-token".to_string())))),
        base_url_override: Some(base.clone()),
        timeout: Duration::from_secs(5),
        include_summary: true,
    });
    assert!(bearer_client.is_configured());
    let res = bearer_client.search("rust trait objects", 3).await;
    assert!(res.is_success(), "unexpected error: {:?}", res.error);
    assert_eq!(res.records.len(), 3);
    assert_eq!(res.records[0].title, "Discovery Engine & Search");
    assert_eq!(
        res.records[0].snippet,
        "Use Discovery Engine v1 for grounded search."
    );
    assert_eq!(
        res.records[1].snippet,
        "Extracted answer content for query."
    );
    assert_eq!(res.records[2].title, "StructData Fallback");
    assert_eq!(
        res.summary.as_deref(),
        Some("Grounded summary for rust trait objects.")
    );
    assert_eq!(state.vertex_hits.load(Ordering::SeqCst), 1);

    // 4. API key auth via `?key=...` query param + engine_id target
    let api_key_client = GeminiAgentSearchClient::new(VertexAISearchConfig {
        project_id: "gorgon-proj".to_string(),
        location: "us".to_string(),
        collection: "default_collection".to_string(),
        data_store_id: None,
        engine_id: Some("my-engine".to_string()),
        serving_config: "default_search".to_string(),
        access_token: None,
        api_key: Some("vertex-secret-api-key".to_string()),
        token_provider: None,
        base_url_override: Some(base.clone()),
        timeout: Duration::from_secs(5),
        include_summary: true,
    });
    let key_res = api_key_client.search("gorgon", 2).await;
    assert!(
        key_res.is_success(),
        "unexpected error: {:?}",
        key_res.error
    );
    assert_eq!(key_res.records.len(), 2);

    // 5. Error handling (429 + 403) redacts credentials
    let rate_res = api_key_client.search("trigger-429", 2).await;
    assert!(!rate_res.is_success());
    let rate_err = rate_res.error.unwrap();
    assert!(rate_err.contains("429"));
    assert!(!rate_err.contains("vertex-secret-api-key"));

    let bad_auth = VertexAISearchClient::new(VertexAISearchConfig {
        project_id: "gorgon-proj".to_string(),
        location: "global".to_string(),
        collection: "default_collection".to_string(),
        data_store_id: Some("code-docs".to_string()),
        engine_id: None,
        serving_config: "default_search".to_string(),
        access_token: Some("wrong-secret-token".to_string()),
        api_key: None,
        token_provider: None,
        base_url_override: Some(base),
        timeout: Duration::from_secs(5),
        include_summary: false,
    });
    let auth_res = bad_auth.search("test", 2).await;
    assert!(!auth_res.is_success());
    let auth_err = auth_res.error.unwrap();
    assert!(auth_err.contains("403"));
    assert!(!auth_err.contains("wrong-secret-token"));

    // 6. Provider factory
    assert_eq!(
        create_search_provider(Some("brave"))
            .unwrap()
            .provider_name(),
        "brave"
    );
    assert_eq!(
        create_search_provider(Some("gemini_agent"))
            .unwrap()
            .provider_name(),
        "gemini_agent"
    );
    assert_eq!(
        create_search_provider(Some("vertex_ai"))
            .unwrap()
            .provider_name(),
        "gemini_agent"
    );
    assert!(create_search_provider(Some("unknown_engine")).is_err());
}

#[tokio::test]
async fn firecrawl_client_handles_scrape_map_extract_ssrf_and_errors() {
    let (base, state) = start_mock_server().await;
    let client = FirecrawlClient::new(
        Some("fc-test-key".to_string()),
        Some(base.clone()),
        Duration::from_secs(5),
    );
    assert!(client.is_configured());

    // 1. scrape_url with max_chars truncation
    let scraped = client
        .scrape_url(&ScrapeUrlRequest {
            url: "https://example.com/guide".to_string(),
            formats: vec![
                "markdown".to_string(),
                "html".to_string(),
                "links".to_string(),
            ],
            max_chars: Some(40),
        })
        .await
        .expect("scrape_url should succeed");
    assert!(scraped.truncated);
    assert_eq!(scraped.markdown.as_deref().unwrap().chars().count(), 40);
    assert_eq!(scraped.links.len(), 2);
    assert_eq!(scraped.links[1], "https://example.com/b");

    // 2. map_site with search filter and limit cap
    let mapped = client
        .map_site(&MapSiteRequest {
            url: "https://example.com/docs".to_string(),
            search: Some("api".to_string()),
            limit: Some(2),
        })
        .await
        .expect("map_site should succeed");
    assert_eq!(mapped.total_returned, 2);
    assert!(mapped.truncated);
    assert_eq!(mapped.links[0], "https://example.com/docs/api/1");
    assert_eq!(mapped.links[1], "https://example.com/docs/api/2");

    // 3. extract_structured normal & truncated
    let extracted = client
        .extract_structured(&ExtractStructuredRequest {
            url: "https://example.com/releases".to_string(),
            schema: json!({
                "type": "object",
                "properties": { "version": { "type": "string" } }
            }),
            prompt: Some("Extract version".to_string()),
            max_chars: Some(12_000),
        })
        .await
        .expect("extract_structured should succeed");
    assert!(!extracted.truncated);
    assert_eq!(extracted.data["version"], "0.1.0");
    assert_eq!(extracted.data["prompt_used"], "Extract version");

    let extracted_trunc = client
        .extract_structured(&ExtractStructuredRequest {
            url: "https://example.com/releases".to_string(),
            schema: json!({ "type": "object" }),
            prompt: None,
            max_chars: Some(50),
        })
        .await
        .expect("truncated extract_structured should succeed");
    assert!(extracted_trunc.truncated);
    assert!(extracted_trunc.data.get("truncated_json").is_some());

    let hits_before_ssrf = state.firecrawl_hits.load(Ordering::SeqCst);

    // 4. SSRF & scheme blocking must reject before touching the network
    let blocked_urls = [
        "file:///etc/passwd",
        "ftp://example.com/file",
        "javascript:alert(1)",
        "http://localhost/admin",
        "http://127.0.0.1:8080/secret",
        "http://10.0.0.1/internal",
        "http://172.16.5.1/internal",
        "http://192.168.1.1/router",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/secret",
        "http://[::ffff:127.0.0.1]/secret",
        "http://metadata.google.internal/computeMetadata/v1/",
        "https://user:pass@example.com/private",
    ];
    for bad in blocked_urls {
        let err =
            validate_public_http_url(bad).expect_err(&format!("expected SSRF block for {bad}"));
        assert!(
            matches!(err, ToolError::SsrfBlocked { .. }),
            "got {err:?} for {bad}"
        );

        let scrape_err = client
            .scrape_url(&ScrapeUrlRequest {
                url: bad.to_string(),
                formats: vec![],
                max_chars: None,
            })
            .await
            .expect_err("scrape_url must block SSRF URL");
        assert!(matches!(scrape_err, ToolError::SsrfBlocked { .. }));
    }
    assert_eq!(
        state.firecrawl_hits.load(Ordering::SeqCst),
        hits_before_ssrf,
        "SSRF-blocked URLs must never hit the Firecrawl API"
    );

    // 5. Missing credentials returns ToolError::Configuration without network call
    let unconfigured = FirecrawlClient::new(None, Some(base.clone()), Duration::from_secs(5));
    assert!(!unconfigured.is_configured());
    let cfg_err = unconfigured
        .scrape_url(&ScrapeUrlRequest {
            url: "https://example.com".to_string(),
            formats: vec![],
            max_chars: None,
        })
        .await
        .expect_err("missing API key must fail");
    assert!(matches!(cfg_err, ToolError::Configuration(_)));
    assert_eq!(
        state.firecrawl_hits.load(Ordering::SeqCst),
        hits_before_ssrf
    );

    // 6. Upstream success=false and HTTP 401
    let upstream_err = client
        .scrape_url(&ScrapeUrlRequest {
            url: "https://example.com/fail-upstream".to_string(),
            formats: vec![],
            max_chars: None,
        })
        .await
        .expect_err("upstream failure should return error");
    assert!(matches!(upstream_err, ToolError::HttpError { .. }));

    let bad_key = FirecrawlClient::new(
        Some("wrong-fc-secret".to_string()),
        Some(base),
        Duration::from_secs(5),
    );
    let auth_err = bad_key
        .map_site(&MapSiteRequest {
            url: "https://example.com".to_string(),
            search: None,
            limit: None,
        })
        .await
        .expect_err("401 should fail");
    assert!(matches!(
        auth_err,
        ToolError::HttpError {
            status: Some(401),
            ..
        }
    ));
    assert!(!auth_err.to_string().contains("wrong-fc-secret"));
}

#[tokio::test]
async fn web_tool_registry_gating_dispatch_and_schema_parity() {
    let (base, _state) = start_mock_server().await;

    // 1. Empty registry is strictly opt-in (0 descriptors) and returns structured config errors
    let empty = WebToolRegistry::new();
    assert!(!empty.has_any_tools());
    assert!(empty.descriptors().is_empty());

    for tool_name in ["web_search", "scrape_url", "map_site", "extract_structured"] {
        assert!(WebToolRegistry::is_web_tool(tool_name));
        let (out, is_err) = empty.dispatch(tool_name, &json!({})).await;
        assert!(is_err);
        assert_eq!(out["is_error"], true);
        assert_eq!(out["error_code"], "provider_not_configured");
    }

    // 2. Populated registry exposes all 4 tools and dispatches end-to-end
    let brave = Arc::new(BraveSearchClient::new(
        "brave-test-secret",
        format!("{base}/brave/search"),
        Duration::from_secs(5),
    ));
    let fc = Arc::new(FirecrawlClient::new(
        Some("fc-test-key".to_string()),
        Some(base),
        Duration::from_secs(5),
    ));
    let registry = WebToolRegistry::new()
        .with_search_provider(brave)
        .with_firecrawl(fc);
    assert!(registry.has_any_tools());
    assert_eq!(registry.descriptors().len(), 4);

    let (ws_out, ws_err) = registry
        .dispatch("web_search", &json!({ "query": "tokio", "count": 2 }))
        .await;
    assert!(!ws_err, "web_search failed: {ws_out}");
    assert_eq!(ws_out["results"].as_array().unwrap().len(), 2);

    let (sc_out, sc_err) = registry
        .dispatch(
            "scrape_url",
            &json!({ "url": "https://example.com", "max_chars": 100 }),
        )
        .await;
    assert!(!sc_err, "scrape_url failed: {sc_out}");
    assert!(sc_out["markdown"]
        .as_str()
        .unwrap()
        .contains("https://example.com"));

    let (mp_out, mp_err) = registry
        .dispatch(
            "map_site",
            &json!({ "url": "https://example.com", "limit": 2 }),
        )
        .await;
    assert!(!mp_err, "map_site failed: {mp_out}");
    assert_eq!(mp_out["total_returned"], 2);

    let (ex_out, ex_err) = registry
        .dispatch(
            "extract_structured",
            &json!({
                "url": "https://example.com",
                "schema": { "type": "object", "properties": { "version": { "type": "string" } } }
            }),
        )
        .await;
    assert!(!ex_err, "extract_structured failed: {ex_out}");
    assert_eq!(ex_out["data"]["version"], "0.1.0");

    // 3. SSRF through registry returns structured ssrf_blocked envelope
    let (ssrf_out, ssrf_err) = registry
        .dispatch("scrape_url", &json!({ "url": "http://127.0.0.1/secret" }))
        .await;
    assert!(ssrf_err);
    assert_eq!(ssrf_out["error_code"], "ssrf_blocked");

    // 4. Schema parity with src/data/tool_sources.py
    let all = all_web_tool_descriptors();
    assert_eq!(all.len(), 4);
    let by_name: HashMap<String, _> = all.into_iter().map(|d| (d.name.clone(), d)).collect();

    let ws = &by_name["web_search"];
    assert_eq!(ws, &web_search_tool_descriptor());
    assert_eq!(ws.parameters["required"], json!(["query"]));
    assert_eq!(ws.parameters["properties"]["count"]["default"], json!(5));
    assert_eq!(ws.parameters["properties"]["count"]["maximum"], json!(10));

    let sc = &by_name["scrape_url"];
    assert_eq!(sc.parameters["required"], json!(["url"]));
    assert_eq!(
        sc.parameters["properties"]["url"]["pattern"],
        json!("^https?://")
    );
    assert_eq!(
        sc.parameters["properties"]["formats"]["items"]["enum"],
        json!(["markdown", "html", "links"])
    );
    assert_eq!(
        sc.parameters["properties"]["max_chars"]["default"],
        json!(12000)
    );
    assert_eq!(
        sc.parameters["properties"]["max_chars"]["maximum"],
        json!(24000)
    );

    let mp = &by_name["map_site"];
    assert_eq!(mp.parameters["required"], json!(["url"]));
    assert_eq!(mp.parameters["properties"]["limit"]["default"], json!(50));
    assert_eq!(mp.parameters["properties"]["limit"]["maximum"], json!(200));

    let ex = &by_name["extract_structured"];
    assert_eq!(ex.parameters["required"], json!(["url", "schema"]));
    assert_eq!(
        ex.parameters["properties"]["schema"]["type"],
        json!("object")
    );
    assert_eq!(
        ex.parameters["properties"]["max_chars"]["default"],
        json!(12000)
    );
    assert_eq!(
        ex.parameters["properties"]["max_chars"]["maximum"],
        json!(24000)
    );
}

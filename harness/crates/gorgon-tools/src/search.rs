//! Pluggable web search providers (`BraveSearchClient`, `GeminiAgentSearchClient` /
//! `VertexAISearchClient`) and `web_search` tool executor.
//!
//! Ported from `openspec/specs/runtime/pluggable-search-providers/spec.md` and the
//! retired Python `src/agent/search.py` implementation.

use std::collections::HashMap;
use std::env;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::ToolError;
use crate::sandbox::BoxFuture;
use crate::web_safety::{clean_text, redact_secret, truncate_snippet};
use crate::ToolDescriptor;

/// Default Brave Search API endpoint.
pub const BRAVE_SEARCH_ENDPOINT: &str = "https://api.search.brave.com/res/v1/web/search";
/// Default Google Cloud Discovery Engine global host.
pub const DISCOVERY_ENGINE_GLOBAL_HOST: &str = "https://discoveryengine.googleapis.com";
/// Default search provider name when `GORGON_SEARCH_PROVIDER` is unset.
pub const DEFAULT_SEARCH_PROVIDER: &str = "brave";
/// Default HTTP timeout for search requests.
pub const DEFAULT_SEARCH_TIMEOUT: Duration = Duration::from_secs(5);
/// Default number of search results returned per query.
pub const DEFAULT_SEARCH_COUNT: usize = 5;
/// Hard upper bound on search results returned per query.
pub const MAX_SEARCH_COUNT: usize = 10;
/// Maximum characters retained per distilled search snippet.
pub const MAX_SNIPPET_CHARS: usize = 300;

/// Single distilled web search hit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchRecord {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// Structured result returned by a [`SearchProvider`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchResult {
    pub records: Vec<SearchRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default)]
    pub cached: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

impl SearchResult {
    /// Returns `true` when the search completed without error.
    pub fn is_success(&self) -> bool {
        self.error.is_none()
    }

    /// Creates an error [`SearchResult`].
    pub fn err(message: impl Into<String>) -> Self {
        Self {
            records: Vec::new(),
            error: Some(message.into()),
            cached: false,
            summary: None,
        }
    }

    /// Converts the result to a structured JSON value suitable for tool observations.
    pub fn to_json_value(&self) -> Value {
        if let Some(err) = &self.error {
            return json!({
                "is_error": true,
                "error_code": "search_error",
                "error": err,
            });
        }
        if let Some(summary) = &self.summary {
            json!({
                "summary": summary,
                "results": self.records,
                "cached": self.cached,
            })
        } else {
            json!({
                "results": self.records,
                "cached": self.cached,
            })
        }
    }
}

/// Pluggable async trait for web search discovery providers.
pub trait SearchProvider: Send + Sync {
    /// Canonical provider name (e.g. `"brave"`, `"gemini_agent"`).
    fn provider_name(&self) -> &'static str;

    /// Execute a web search query and return distilled records or a structured error.
    fn search<'a>(&'a self, query: &'a str, count: usize) -> BoxFuture<'a, SearchResult>;
}

/// Distills a raw Brave Search API JSON payload into compact [`SearchRecord`] entries.
pub fn distill_brave_search_response(raw_response: &Value, count: usize) -> Vec<SearchRecord> {
    let limit = clamp_count(count);
    let Some(raw_results) = raw_response
        .get("web")
        .and_then(|w| w.get("results"))
        .and_then(|r| r.as_array())
    else {
        return Vec::new();
    };

    let mut distilled = Vec::with_capacity(raw_results.len().min(limit));
    for item in raw_results.iter().take(limit) {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let title = clean_text(
            obj.get("title")
                .and_then(|v| v.as_str())
                .unwrap_or_default(),
        );
        let url = obj
            .get("url")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        let raw_snippet = obj
            .get("description")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .or_else(|| obj.get("snippet").and_then(|v| v.as_str()))
            .unwrap_or_default();
        let snippet = truncate_snippet(&clean_text(raw_snippet), MAX_SNIPPET_CHARS);
        distilled.push(SearchRecord {
            title,
            url,
            snippet,
        });
    }
    distilled
}

/// Distills a Google Cloud Discovery Engine v1 `:search` response into compact
/// [`SearchRecord`] entries plus an optional generative summary.
pub fn distill_vertex_search_response(
    raw_response: &Value,
    count: usize,
) -> (Vec<SearchRecord>, Option<String>) {
    let limit = clamp_count(count);
    let mut distilled = Vec::new();

    if let Some(raw_results) = raw_response.get("results").and_then(|r| r.as_array()) {
        for item in raw_results.iter().take(limit) {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let doc = obj.get("document").and_then(|v| v.as_object());
            let derived = doc
                .and_then(|d| d.get("derivedStructData"))
                .and_then(|v| v.as_object());
            let struct_data = doc
                .and_then(|d| d.get("structData"))
                .and_then(|v| v.as_object());

            let raw_title = derived
                .and_then(|d| d.get("title"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    struct_data
                        .and_then(|s| s.get("title"))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                })
                .or_else(|| doc.and_then(|d| d.get("name")).and_then(|v| v.as_str()))
                .unwrap_or_default();
            let title = clean_text(raw_title);

            let url = derived
                .and_then(|d| d.get("link").or_else(|| d.get("url")))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    struct_data
                        .and_then(|s| s.get("url").or_else(|| s.get("link")))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                })
                .unwrap_or_default()
                .trim()
                .to_string();

            let mut raw_snippet = derived
                .and_then(|d| d.get("snippets"))
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first())
                .and_then(|first| {
                    first
                        .get("snippet")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .or_else(|| first.get("htmlSnippet").and_then(|v| v.as_str()))
                })
                .unwrap_or_default();

            if raw_snippet.is_empty() {
                raw_snippet = derived
                    .and_then(|d| d.get("extractive_answers"))
                    .and_then(|v| v.as_array())
                    .and_then(|arr| arr.first())
                    .and_then(|first| first.get("content").and_then(|v| v.as_str()))
                    .unwrap_or_default();
            }

            if raw_snippet.is_empty() {
                raw_snippet = derived
                    .and_then(|d| d.get("htmlSnippet"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        struct_data
                            .and_then(|s| s.get("snippet").or_else(|| s.get("description")))
                            .and_then(|v| v.as_str())
                    })
                    .unwrap_or_default();
            }

            let snippet = truncate_snippet(&clean_text(raw_snippet), MAX_SNIPPET_CHARS);
            distilled.push(SearchRecord {
                title,
                url,
                snippet,
            });
        }
    }

    let summary = raw_response
        .get("summary")
        .and_then(|s| s.get("summaryText"))
        .and_then(|v| v.as_str())
        .map(clean_text)
        .filter(|s| !s.is_empty());

    (distilled, summary)
}

fn clamp_count(count: usize) -> usize {
    count.clamp(1, MAX_SEARCH_COUNT)
}

/// Client for the Brave Search API with in-session query caching, timeouts, and distillation.
#[derive(Debug)]
pub struct BraveSearchClient {
    api_key: String,
    endpoint: String,
    timeout: Duration,
    http: Client,
    cache: Mutex<HashMap<(String, usize), SearchResult>>,
}

impl BraveSearchClient {
    /// Creates a [`BraveSearchClient`] reading `BRAVE_API_KEY` (with fallback to
    /// `BRAVE_SEARCH_API_KEY` for compatibility with legacy configs).
    pub fn from_env() -> Self {
        let key = env::var("BRAVE_API_KEY")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                env::var("BRAVE_SEARCH_API_KEY")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })
            .unwrap_or_default();
        Self::new(key, BRAVE_SEARCH_ENDPOINT, DEFAULT_SEARCH_TIMEOUT)
    }

    /// Creates a [`BraveSearchClient`] with explicit key, endpoint, and timeout.
    pub fn new(api_key: impl Into<String>, endpoint: impl Into<String>, timeout: Duration) -> Self {
        let http = Client::builder()
            .timeout(timeout)
            .build()
            .unwrap_or_else(|_| Client::new());
        Self {
            api_key: api_key.into().trim().to_string(),
            endpoint: endpoint.into().trim().to_string(),
            timeout,
            http,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// Returns `true` when an API key is configured.
    pub fn is_configured(&self) -> bool {
        !self.api_key.is_empty()
    }

    /// Clears the in-session query cache.
    pub fn clear_cache(&self) {
        if let Ok(mut guard) = self.cache.lock() {
            guard.clear();
        }
    }

    /// Returns the number of cached queries in this session.
    pub fn cache_size(&self) -> usize {
        self.cache.lock().map(|g| g.len()).unwrap_or(0)
    }

    async fn execute_search(&self, query: &str, count: usize) -> SearchResult {
        let q = query.trim();
        if q.is_empty() {
            return SearchResult::err("Search query cannot be empty.");
        }

        let clamped_count = clamp_count(count);
        let cache_key = (q.to_ascii_lowercase(), clamped_count);

        if let Ok(guard) = self.cache.lock() {
            if let Some(cached) = guard.get(&cache_key) {
                return SearchResult {
                    records: cached.records.clone(),
                    error: cached.error.clone(),
                    cached: true,
                    summary: cached.summary.clone(),
                };
            }
        }

        if self.api_key.is_empty() {
            return SearchResult::err(
                "BRAVE_API_KEY (or BRAVE_SEARCH_API_KEY) is not set. Web search requires a Brave Search API key.",
            );
        }

        let resp = match self
            .http
            .get(&self.endpoint)
            .query(&[("q", q), ("count", &clamped_count.to_string())])
            .header("Accept", "application/json")
            .header("X-Subscription-Token", &self.api_key)
            .header("User-Agent", "gorgon-agent/1.0")
            .timeout(self.timeout)
            .send()
            .await
        {
            Ok(resp) => resp,
            Err(err) => {
                let msg = if err.is_timeout() {
                    format!(
                        "Brave search request timed out after {:.1}s for query: {q:?}",
                        self.timeout.as_secs_f64()
                    )
                } else {
                    format!("Brave search network error: {err}")
                };
                return SearchResult::err(redact_secret(&msg, Some(&self.api_key)));
            }
        };

        let status = resp.status();
        if !status.is_success() {
            let code = status.as_u16();
            let detail = match code {
                401 | 403 => {
                    format!("authentication failed (HTTP {code}): Invalid or unauthorized API key")
                }
                429 => "rate limit exceeded (HTTP 429): Too many search requests".to_string(),
                _ => format!(
                    "HTTP request failed with status code {code}: {}",
                    status.canonical_reason().unwrap_or("unknown")
                ),
            };
            return SearchResult::err(redact_secret(
                &format!("Brave search API {detail}"),
                Some(&self.api_key),
            ));
        }

        let payload: Value = match resp.json().await {
            Ok(val) => val,
            Err(err) => {
                return SearchResult::err(redact_secret(
                    &format!("Failed to decode Brave search API response as JSON: {err}"),
                    Some(&self.api_key),
                ));
            }
        };

        let records = distill_brave_search_response(&payload, clamped_count);
        let result = SearchResult {
            records,
            error: None,
            cached: false,
            summary: None,
        };
        if let Ok(mut guard) = self.cache.lock() {
            guard.insert(cache_key, result.clone());
        }
        result
    }
}

impl SearchProvider for BraveSearchClient {
    fn provider_name(&self) -> &'static str {
        "brave"
    }

    fn search<'a>(&'a self, query: &'a str, count: usize) -> BoxFuture<'a, SearchResult> {
        Box::pin(self.execute_search(query, count))
    }
}

/// Injectable token provider closure for [`GeminiAgentSearchClient`].
pub type TokenProviderFn = Arc<dyn Fn() -> Result<Option<String>, String> + Send + Sync>;

/// Configuration for [`GeminiAgentSearchClient`] / [`VertexAISearchClient`].
#[derive(Clone)]
pub struct VertexAISearchConfig {
    pub project_id: String,
    pub location: String,
    pub collection: String,
    pub data_store_id: Option<String>,
    pub engine_id: Option<String>,
    pub serving_config: String,
    pub access_token: Option<String>,
    pub api_key: Option<String>,
    pub token_provider: Option<TokenProviderFn>,
    pub base_url_override: Option<String>,
    pub timeout: Duration,
    pub include_summary: bool,
}

impl std::fmt::Debug for VertexAISearchConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VertexAISearchConfig")
            .field("project_id", &self.project_id)
            .field("location", &self.location)
            .field("collection", &self.collection)
            .field("data_store_id", &self.data_store_id)
            .field("engine_id", &self.engine_id)
            .field("serving_config", &self.serving_config)
            .field("has_access_token", &self.access_token.is_some())
            .field("has_api_key", &self.api_key.is_some())
            .field("has_token_provider", &self.token_provider.is_some())
            .field("base_url_override", &self.base_url_override)
            .field("timeout", &self.timeout)
            .field("include_summary", &self.include_summary)
            .finish()
    }
}

impl VertexAISearchConfig {
    /// Builds configuration from standard Google Cloud / Vertex AI Search environment variables.
    pub fn from_env() -> Self {
        let project_id = env::var("VERTEX_AI_SEARCH_PROJECT_ID")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                env::var("GOOGLE_CLOUD_PROJECT")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })
            .unwrap_or_default()
            .trim()
            .to_string();
        let location = env::var("VERTEX_AI_SEARCH_LOCATION")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "global".to_string())
            .trim()
            .to_ascii_lowercase();
        let collection = env::var("VERTEX_AI_SEARCH_COLLECTION")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "default_collection".to_string())
            .trim()
            .to_string();
        let data_store_id = env::var("VERTEX_AI_SEARCH_DATA_STORE_ID")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let engine_id = env::var("VERTEX_AI_SEARCH_ENGINE_ID")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let serving_config = env::var("VERTEX_AI_SEARCH_SERVING_CONFIG")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "default_search".to_string())
            .trim()
            .to_string();
        let access_token = env::var("GOOGLE_CLOUD_ACCESS_TOKEN")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                env::var("VERTEX_AI_SEARCH_ACCESS_TOKEN")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })
            .map(|s| s.trim().to_string());
        let api_key = env::var("VERTEX_AI_SEARCH_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        Self {
            project_id,
            location,
            collection,
            data_store_id,
            engine_id,
            serving_config,
            access_token,
            api_key,
            token_provider: None,
            base_url_override: None,
            timeout: DEFAULT_SEARCH_TIMEOUT,
            include_summary: true,
        }
    }
}

/// Google Cloud Vertex AI Search / Gemini Agent Search client (Discovery Engine v1 REST).
///
/// Supports global and regional endpoints, `data_store_id` or `engine_id` targets,
/// bearer token / injectable token provider / API key auth, and response distillation.
pub struct GeminiAgentSearchClient {
    config: VertexAISearchConfig,
    http: Client,
    cache: Mutex<HashMap<(String, usize), SearchResult>>,
}

/// Canonical alias matching the OpenSpec (`VertexAISearchClient`).
pub type VertexAISearchClient = GeminiAgentSearchClient;

impl std::fmt::Debug for GeminiAgentSearchClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeminiAgentSearchClient")
            .field("config", &self.config)
            .field("cache_size", &self.cache_size())
            .finish()
    }
}

impl GeminiAgentSearchClient {
    /// Creates a client from environment variables.
    pub fn from_env() -> Self {
        Self::new(VertexAISearchConfig::from_env())
    }

    /// Creates a client with explicit [`VertexAISearchConfig`].
    pub fn new(mut config: VertexAISearchConfig) -> Self {
        config.project_id = config.project_id.trim().to_string();
        config.location = {
            let l = config.location.trim().to_ascii_lowercase();
            if l.is_empty() {
                "global".to_string()
            } else {
                l
            }
        };
        config.collection = {
            let c = config.collection.trim().to_string();
            if c.is_empty() {
                "default_collection".to_string()
            } else {
                c
            }
        };
        config.serving_config = {
            let s = config.serving_config.trim().to_string();
            if s.is_empty() {
                "default_search".to_string()
            } else {
                s
            }
        };
        config.data_store_id = config
            .data_store_id
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        config.engine_id = config
            .engine_id
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        config.access_token = config
            .access_token
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        config.api_key = config
            .api_key
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let http = Client::builder()
            .timeout(config.timeout)
            .build()
            .unwrap_or_else(|_| Client::new());
        Self {
            config,
            http,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// Returns `true` when project, target (`data_store_id` or `engine_id`), and credentials are configured.
    pub fn is_configured(&self) -> bool {
        !self.config.project_id.is_empty()
            && (self.config.engine_id.is_some() || self.config.data_store_id.is_some())
            && (self.config.token_provider.is_some()
                || self.config.access_token.is_some()
                || self.config.api_key.is_some())
    }

    /// Clears the in-session query cache.
    pub fn clear_cache(&self) {
        if let Ok(mut guard) = self.cache.lock() {
            guard.clear();
        }
    }

    /// Returns the number of cached queries in this session.
    pub fn cache_size(&self) -> usize {
        self.cache.lock().map(|g| g.len()).unwrap_or(0)
    }

    /// Builds and validates the Discovery Engine v1 `:search` endpoint URL.
    pub fn build_endpoint_url(&self) -> Result<String, ToolError> {
        if self.config.project_id.is_empty() {
            return Err(ToolError::Configuration(
                "Vertex AI Search requires project_id (set VERTEX_AI_SEARCH_PROJECT_ID or GOOGLE_CLOUD_PROJECT)."
                    .to_string(),
            ));
        }
        if self.config.engine_id.is_none() && self.config.data_store_id.is_none() {
            return Err(ToolError::Configuration(
                "Vertex AI Search requires either data_store_id or engine_id (set VERTEX_AI_SEARCH_DATA_STORE_ID or VERTEX_AI_SEARCH_ENGINE_ID)."
                    .to_string(),
            ));
        }

        static GCP_LOCATION_RE: OnceLock<Regex> = OnceLock::new();
        let loc_re = GCP_LOCATION_RE.get_or_init(|| {
            Regex::new(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$").expect("valid location regex")
        });
        if !loc_re.is_match(&self.config.location) {
            return Err(ToolError::Configuration(format!(
                "Invalid Vertex AI Search location {:?}: expected lowercase GCP location matching ^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$.",
                self.config.location
            )));
        }

        validate_discovery_segment("project_id", &self.config.project_id)?;
        validate_discovery_segment("collection", &self.config.collection)?;
        validate_discovery_segment("serving_config", &self.config.serving_config)?;

        let target_segment = if let Some(engine_id) = &self.config.engine_id {
            validate_discovery_segment("engine_id", engine_id)?;
            format!("engines/{engine_id}")
        } else {
            let data_store_id = self
                .config
                .data_store_id
                .as_deref()
                .expect("checked data_store_id or engine_id above");
            validate_discovery_segment("data_store_id", data_store_id)?;
            format!("dataStores/{data_store_id}")
        };

        let host = if let Some(override_base) = &self.config.base_url_override {
            override_base.trim_end_matches('/').to_string()
        } else if self.config.location == "global" {
            DISCOVERY_ENGINE_GLOBAL_HOST.to_string()
        } else {
            format!(
                "https://{}-discoveryengine.googleapis.com",
                self.config.location
            )
        };

        Ok(format!(
            "{host}/v1/projects/{}/locations/{}/collections/{}/{target_segment}/servingConfigs/{}:search",
            self.config.project_id,
            self.config.location,
            self.config.collection,
            self.config.serving_config
        ))
    }

    fn resolve_auth(&self) -> Result<Option<(VertexAuthKind, String)>, String> {
        if let Some(provider) = &self.config.token_provider {
            if let Some(tok) = provider()? {
                let trimmed = tok.trim();
                if !trimmed.is_empty() {
                    return Ok(Some((VertexAuthKind::Bearer, trimmed.to_string())));
                }
            }
        }
        if let Some(tok) = &self.config.access_token {
            if !tok.is_empty() {
                return Ok(Some((VertexAuthKind::Bearer, tok.clone())));
            }
        }
        if let Some(key) = &self.config.api_key {
            if !key.is_empty() {
                return Ok(Some((VertexAuthKind::ApiKey, key.clone())));
            }
        }
        Ok(None)
    }

    async fn execute_search(&self, query: &str, count: usize) -> SearchResult {
        let q = query.trim();
        if q.is_empty() {
            return SearchResult::err("Search query cannot be empty.");
        }

        let clamped_count = clamp_count(count);
        let cache_key = (q.to_ascii_lowercase(), clamped_count);

        if let Ok(guard) = self.cache.lock() {
            if let Some(cached) = guard.get(&cache_key) {
                return SearchResult {
                    records: cached.records.clone(),
                    error: cached.error.clone(),
                    cached: true,
                    summary: cached.summary.clone(),
                };
            }
        }

        let endpoint_url = match self.build_endpoint_url() {
            Ok(url) => url,
            Err(err) => {
                let secret = self
                    .config
                    .api_key
                    .as_deref()
                    .or(self.config.access_token.as_deref());
                return SearchResult::err(redact_secret(&err.to_string(), secret));
            }
        };

        let auth = match self.resolve_auth() {
            Ok(Some(pair)) => pair,
            Ok(None) => {
                return SearchResult::err(
                    "Vertex AI Search credentials are not configured. Set GOOGLE_CLOUD_ACCESS_TOKEN, VERTEX_AI_SEARCH_ACCESS_TOKEN, VERTEX_AI_SEARCH_API_KEY, or provide a token_provider.",
                );
            }
            Err(err) => {
                let secret = self
                    .config
                    .api_key
                    .as_deref()
                    .or(self.config.access_token.as_deref());
                return SearchResult::err(redact_secret(
                    &format!("Vertex AI Search credential resolution failed: {err}"),
                    secret,
                ));
            }
        };

        let (auth_kind, auth_value) = auth;

        let mut content_search_spec = json!({
            "snippetSpec": { "returnSnippet": true }
        });
        if self.config.include_summary {
            content_search_spec["summarySpec"] = json!({
                "summaryResultCount": clamped_count.min(5),
                "includeCitations": true,
            });
        }
        let body = json!({
            "query": q,
            "pageSize": clamped_count,
            "contentSearchSpec": content_search_spec,
        });

        let mut req_builder = self
            .http
            .post(&endpoint_url)
            .header("Accept", "application/json")
            .header("Content-Type", "application/json")
            .header("User-Agent", "gorgon-agent/1.0")
            .timeout(self.config.timeout)
            .json(&body);

        req_builder = match auth_kind {
            VertexAuthKind::Bearer => {
                req_builder.header("Authorization", format!("Bearer {auth_value}"))
            }
            VertexAuthKind::ApiKey => req_builder.query(&[("key", &auth_value)]),
        };

        let resp = match req_builder.send().await {
            Ok(resp) => resp,
            Err(err) => {
                let msg = if err.is_timeout() {
                    format!(
                        "Vertex AI Search request timed out after {:.1}s for query: {q:?}",
                        self.config.timeout.as_secs_f64()
                    )
                } else {
                    format!("Vertex AI Search network error: {err}")
                };
                return SearchResult::err(redact_secret(&msg, Some(&auth_value)));
            }
        };

        let status = resp.status();
        if !status.is_success() {
            let code = status.as_u16();
            let detail = match code {
                401 | 403 => format!(
                    "authentication/authorization failed (HTTP {code}): Invalid or unauthorized credentials"
                ),
                429 => "rate limit exceeded (HTTP 429): Too many search requests".to_string(),
                _ => format!(
                    "HTTP request failed with status code {code}: {}",
                    status.canonical_reason().unwrap_or("unknown")
                ),
            };
            return SearchResult::err(redact_secret(
                &format!("Vertex AI Search API {detail}"),
                Some(&auth_value),
            ));
        }

        let payload: Value = match resp.json().await {
            Ok(val) => val,
            Err(err) => {
                return SearchResult::err(redact_secret(
                    &format!("Failed to decode Vertex AI Search API response as JSON: {err}"),
                    Some(&auth_value),
                ));
            }
        };

        let (records, summary) = distill_vertex_search_response(&payload, clamped_count);
        let result = SearchResult {
            records,
            error: None,
            cached: false,
            summary,
        };
        if let Ok(mut guard) = self.cache.lock() {
            guard.insert(cache_key, result.clone());
        }
        result
    }
}

impl SearchProvider for GeminiAgentSearchClient {
    fn provider_name(&self) -> &'static str {
        "gemini_agent"
    }

    fn search<'a>(&'a self, query: &'a str, count: usize) -> BoxFuture<'a, SearchResult> {
        Box::pin(self.execute_search(query, count))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VertexAuthKind {
    Bearer,
    ApiKey,
}

fn validate_discovery_segment(name: &str, value: &str) -> Result<(), ToolError> {
    static SEGMENT_RE: OnceLock<Regex> = OnceLock::new();
    let re = SEGMENT_RE
        .get_or_init(|| Regex::new(r"^[A-Za-z0-9._-]+$").expect("valid discovery segment regex"));
    if value == "." || value == ".." || !re.is_match(value) {
        return Err(ToolError::Configuration(format!(
            "Invalid Vertex AI Search {name} {value:?}: expected characters matching ^[A-Za-z0-9._-]+$ (excluding '.' and '..')."
        )));
    }
    Ok(())
}

/// Instantiates a [`SearchProvider`] from an explicit provider name or `GORGON_SEARCH_PROVIDER`.
///
/// Supported provider names: `"brave"` (default), `"gemini_agent"`, `"vertex_ai"`.
pub fn create_search_provider(
    provider: Option<&str>,
) -> Result<Arc<dyn SearchProvider>, ToolError> {
    let raw = match provider {
        Some(p) => p.to_string(),
        None => env::var("GORGON_SEARCH_PROVIDER")
            .unwrap_or_else(|_| DEFAULT_SEARCH_PROVIDER.to_string()),
    };
    let selected = raw.trim().to_ascii_lowercase();
    match selected.as_str() {
        "" | "brave" => Ok(Arc::new(BraveSearchClient::from_env())),
        "gemini_agent" | "vertex_ai" => Ok(Arc::new(GeminiAgentSearchClient::from_env())),
        other => Err(ToolError::Configuration(format!(
            "Unknown search provider {other:?}: expected 'brave', 'gemini_agent', or 'vertex_ai'"
        ))),
    }
}

/// Returns `Some(provider)` when credentials for the selected `GORGON_SEARCH_PROVIDER`
/// are configured in the environment; returns `None` otherwise (opt-in gating).
pub fn configured_search_provider_from_env() -> Option<Arc<dyn SearchProvider>> {
    let selected = env::var("GORGON_SEARCH_PROVIDER")
        .unwrap_or_else(|_| DEFAULT_SEARCH_PROVIDER.to_string())
        .trim()
        .to_ascii_lowercase();
    match selected.as_str() {
        "" | "brave" => {
            let client = BraveSearchClient::from_env();
            if client.is_configured() {
                Some(Arc::new(client))
            } else {
                None
            }
        }
        "gemini_agent" | "vertex_ai" => {
            let client = GeminiAgentSearchClient::from_env();
            if client.is_configured() {
                Some(Arc::new(client))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Returns the canonical JSON Schema [`ToolDescriptor`] for `web_search`
/// matching `src/data/tool_sources.py::WEB_SEARCH_TOOL`.
pub fn web_search_tool_descriptor() -> ToolDescriptor {
    ToolDescriptor {
        name: "web_search".to_string(),
        description:
            "Search the web for technical documentation, API references, and error signatures"
                .to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query keywords or error signature"
                },
                "count": {
                    "type": "integer",
                    "description": "Number of search results to return (default: 5, max: 10)",
                    "default": 5,
                    "maximum": 10
                }
            },
            "required": ["query"]
        }),
    }
}

/// Executes a `web_search` tool call against `provider`, returning `(output_json, is_error)`.
pub async fn execute_web_search(provider: &dyn SearchProvider, args: &Value) -> (Value, bool) {
    let Some(query) = args.get("query").and_then(|v| v.as_str()) else {
        return (
            json!({
                "is_error": true,
                "error_code": "invalid_arguments",
                "error": "argument `query` must be a non-empty string",
            }),
            true,
        );
    };
    let count = args
        .get("count")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(DEFAULT_SEARCH_COUNT);

    let res = provider.search(query, count).await;
    let is_err = !res.is_success();
    (res.to_json_value(), is_err)
}

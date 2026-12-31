//! Firecrawl-compatible web extraction client (`scrape_url`, `map_site`,
//! `extract_structured`) with strict SSRF/scheme validation, bounded output caps,
//! and structured error envelopes.
//!
//! Tool schemas match `src/data/tool_sources.py` (`SCRAPE_URL_TOOL`,
//! `MAP_SITE_TOOL`, `EXTRACT_STRUCTURED_TOOL`).

use std::env;
use std::time::Duration;

use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::ToolError;
use crate::web_safety::{redact_secret, truncate_chars, validate_public_http_url};
use crate::ToolDescriptor;

/// Default Firecrawl API base URL.
pub const DEFAULT_FIRECRAWL_BASE_URL: &str = "https://api.firecrawl.dev";
/// Default HTTP timeout for Firecrawl extraction calls.
pub const DEFAULT_FIRECRAWL_TIMEOUT: Duration = Duration::from_secs(30);
/// Default character budget for `scrape_url` and `extract_structured`.
pub const DEFAULT_MAX_CHARS: usize = 12_000;
/// Hard upper bound on character budget for `scrape_url` and `extract_structured`.
pub const HARD_MAX_CHARS: usize = 24_000;
/// Default maximum discovered URLs for `map_site`.
pub const DEFAULT_MAP_LIMIT: usize = 50;
/// Hard upper bound on discovered URLs for `map_site`.
pub const HARD_MAP_LIMIT: usize = 200;

/// Supported `scrape_url` output formats.
const ALLOWED_SCRAPE_FORMATS: &[&str] = &["markdown", "html", "links"];

/// Request parameters for [`FirecrawlClient::scrape_url`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrapeUrlRequest {
    pub url: String,
    #[serde(default)]
    pub formats: Vec<String>,
    #[serde(default)]
    pub max_chars: Option<usize>,
}

/// Bounded response returned by [`FirecrawlClient::scrape_url`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScrapeUrlResponse {
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub markdown: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub html: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub links: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    pub truncated: bool,
}

/// Request parameters for [`FirecrawlClient::map_site`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MapSiteRequest {
    pub url: String,
    #[serde(default)]
    pub search: Option<String>,
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Bounded response returned by [`FirecrawlClient::map_site`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MapSiteResponse {
    pub url: String,
    pub links: Vec<String>,
    pub total_returned: usize,
    pub truncated: bool,
}

/// Request parameters for [`FirecrawlClient::extract_structured`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractStructuredRequest {
    pub url: String,
    pub schema: Value,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub max_chars: Option<usize>,
}

/// Bounded response returned by [`FirecrawlClient::extract_structured`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractStructuredResponse {
    pub url: String,
    pub data: Value,
    pub truncated: bool,
}

/// HTTP client for Firecrawl v1 extraction endpoints (`scrape`, `map`, `extract`).
#[derive(Debug, Clone)]
pub struct FirecrawlClient {
    api_key: Option<String>,
    base_url: String,
    timeout: Duration,
    allow_unauthenticated: bool,
    http: Client,
}

impl FirecrawlClient {
    /// Creates a [`FirecrawlClient`] reading `FIRECRAWL_API_KEY` and `FIRECRAWL_BASE_URL`.
    pub fn from_env() -> Self {
        let api_key = env::var("FIRECRAWL_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let base_url = env::var("FIRECRAWL_BASE_URL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self::new(api_key, base_url, DEFAULT_FIRECRAWL_TIMEOUT)
    }

    /// Creates a [`FirecrawlClient`] with explicit key, optional base URL, and timeout.
    pub fn new(api_key: Option<String>, base_url: Option<String>, timeout: Duration) -> Self {
        let clean_key = api_key
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let clean_base = base_url
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_FIRECRAWL_BASE_URL.to_string());
        let http = Client::builder()
            .timeout(timeout)
            .build()
            .unwrap_or_else(|_| Client::new());
        Self {
            api_key: clean_key,
            base_url: clean_base,
            timeout,
            allow_unauthenticated: false,
            http,
        }
    }

    /// Allows unauthenticated requests (for self-hosted Firecrawl deployments without auth).
    pub fn with_allow_unauthenticated(mut self, allow: bool) -> Self {
        self.allow_unauthenticated = allow;
        self
    }

    /// Returns `true` when credentials are configured (or unauthenticated self-hosted mode is enabled).
    pub fn is_configured(&self) -> bool {
        self.api_key.is_some() || self.allow_unauthenticated
    }

    /// Returns the configured Firecrawl API base URL.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn require_credentials(&self) -> Result<Option<&str>, ToolError> {
        if let Some(key) = self.api_key.as_deref() {
            return Ok(Some(key));
        }
        if self.allow_unauthenticated {
            return Ok(None);
        }
        Err(ToolError::Configuration(
            "FIRECRAWL_API_KEY is not set. Firecrawl web extraction tools require FIRECRAWL_API_KEY."
                .to_string(),
        ))
    }

    async fn post_json(&self, path: &str, body: &Value) -> Result<Value, ToolError> {
        let api_key = self.require_credentials()?;
        let endpoint = format!("{}{}", self.base_url, path);

        let mut req = self
            .http
            .post(&endpoint)
            .header("Accept", "application/json")
            .header("Content-Type", "application/json")
            .header("User-Agent", "gorgon-agent/1.0")
            .timeout(self.timeout)
            .json(body);

        if let Some(key) = api_key {
            req = req.header("Authorization", format!("Bearer {key}"));
        }

        let resp = req.send().await.map_err(|err| {
            if err.is_timeout() {
                ToolError::Timeout(redact_secret(
                    &format!(
                        "Firecrawl request to {path} timed out after {:.1}s",
                        self.timeout.as_secs_f64()
                    ),
                    api_key,
                ))
            } else {
                ToolError::HttpError {
                    provider: "Firecrawl".to_string(),
                    status: None,
                    message: redact_secret(&err.to_string(), api_key),
                }
            }
        })?;

        let status = resp.status();
        if !status.is_success() {
            let code = status.as_u16();
            let body_text = resp.text().await.unwrap_or_default();
            let detail = if !body_text.trim().is_empty() {
                // Extract structured `error` field when present.
                serde_json::from_str::<Value>(&body_text)
                    .ok()
                    .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(String::from))
                    .unwrap_or_else(|| body_text.chars().take(300).collect())
            } else {
                status.canonical_reason().unwrap_or("unknown").to_string()
            };
            return Err(ToolError::HttpError {
                provider: "Firecrawl".to_string(),
                status: Some(code),
                message: redact_secret(&detail, api_key),
            });
        }

        let payload: Value = resp.json().await.map_err(|err| ToolError::DecodeError {
            provider: "Firecrawl".to_string(),
            reason: redact_secret(&err.to_string(), api_key),
        })?;

        if payload.get("success").and_then(|v| v.as_bool()) == Some(false) {
            let err_msg = payload
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("Firecrawl API returned success=false");
            return Err(ToolError::HttpError {
                provider: "Firecrawl".to_string(),
                status: Some(status.as_u16()),
                message: redact_secret(err_msg, api_key),
            });
        }

        Ok(payload)
    }

    /// Scrapes a public HTTP/HTTPS URL into clean markdown/html/links with bounded output caps.
    pub async fn scrape_url(&self, req: &ScrapeUrlRequest) -> Result<ScrapeUrlResponse, ToolError> {
        let validated_url = validate_public_http_url(&req.url)?;

        let formats: Vec<String> = if req.formats.is_empty() {
            vec!["markdown".to_string()]
        } else {
            let mut valid = Vec::with_capacity(req.formats.len());
            for f in &req.formats {
                let lower = f.trim().to_ascii_lowercase();
                if !ALLOWED_SCRAPE_FORMATS.contains(&lower.as_str()) {
                    return Err(ToolError::InvalidArgument(format!(
                        "unsupported scrape format {f:?}; expected one of {:?}",
                        ALLOWED_SCRAPE_FORMATS
                    )));
                }
                if !valid.contains(&lower) {
                    valid.push(lower);
                }
            }
            valid
        };

        let max_chars = req
            .max_chars
            .unwrap_or(DEFAULT_MAX_CHARS)
            .clamp(1, HARD_MAX_CHARS);

        let body = json!({
            "url": validated_url.as_str(),
            "formats": formats,
        });

        let payload = self.post_json("/v1/scrape", &body).await?;
        let data = payload.get("data").unwrap_or(&payload);

        let mut truncated = false;
        let markdown = data.get("markdown").and_then(|v| v.as_str()).map(|text| {
            let (capped, was_trunc) = truncate_chars(text, max_chars);
            truncated |= was_trunc;
            capped
        });

        let html = data.get("html").and_then(|v| v.as_str()).map(|text| {
            let (capped, was_trunc) = truncate_chars(text, max_chars);
            truncated |= was_trunc;
            capped
        });

        let links = data
            .get("links")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        item.as_str().map(str::to_string).or_else(|| {
                            item.get("url").and_then(|u| u.as_str()).map(str::to_string)
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        let metadata = data.get("metadata").cloned();

        Ok(ScrapeUrlResponse {
            url: validated_url.to_string(),
            markdown,
            html,
            links,
            metadata,
            truncated,
        })
    }

    /// Discovers bounded links from a public HTTP/HTTPS site root or documentation prefix.
    pub async fn map_site(&self, req: &MapSiteRequest) -> Result<MapSiteResponse, ToolError> {
        let validated_url = validate_public_http_url(&req.url)?;
        let limit = req
            .limit
            .unwrap_or(DEFAULT_MAP_LIMIT)
            .clamp(1, HARD_MAP_LIMIT);

        let mut body = json!({
            "url": validated_url.as_str(),
            "limit": limit,
        });
        if let Some(search) = req
            .search
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            body["search"] = json!(search);
        }

        let payload = self.post_json("/v1/map", &body).await?;
        let raw_links = payload
            .get("links")
            .or_else(|| payload.get("data").and_then(|d| d.get("links")))
            .and_then(|v| v.as_array());

        let all_links: Vec<String> = raw_links
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        item.as_str().map(str::to_string).or_else(|| {
                            item.get("url").and_then(|u| u.as_str()).map(str::to_string)
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        let truncated = all_links.len() > limit;
        let links: Vec<String> = all_links.into_iter().take(limit).collect();
        let total_returned = links.len();

        Ok(MapSiteResponse {
            url: validated_url.to_string(),
            links,
            total_returned,
            truncated,
        })
    }

    /// Extracts schema-validated structured JSON fields from a public HTTP/HTTPS URL.
    pub async fn extract_structured(
        &self,
        req: &ExtractStructuredRequest,
    ) -> Result<ExtractStructuredResponse, ToolError> {
        let validated_url = validate_public_http_url(&req.url)?;
        if !req.schema.is_object() {
            return Err(ToolError::InvalidArgument(
                "argument `schema` must be a JSON Schema object".to_string(),
            ));
        }

        let max_chars = req
            .max_chars
            .unwrap_or(DEFAULT_MAX_CHARS)
            .clamp(1, HARD_MAX_CHARS);

        let mut body = json!({
            "urls": [validated_url.as_str()],
            "schema": req.schema,
        });
        if let Some(prompt) = req
            .prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            body["prompt"] = json!(prompt);
        }

        let payload = self.post_json("/v1/extract", &body).await?;
        let raw_data = payload.get("data").cloned().unwrap_or(Value::Null);

        let serialized = serde_json::to_string(&raw_data).unwrap_or_default();
        let (data, truncated) = if serialized.chars().count() > max_chars {
            let (capped, _) = truncate_chars(&serialized, max_chars);
            (
                json!({
                    "truncated_json": capped,
                    "original_chars": serialized.chars().count(),
                }),
                true,
            )
        } else {
            (raw_data, false)
        };

        Ok(ExtractStructuredResponse {
            url: validated_url.to_string(),
            data,
            truncated,
        })
    }
}

/// Returns the canonical JSON Schema [`ToolDescriptor`] for `scrape_url`
/// matching `src/data/tool_sources.py::SCRAPE_URL_TOOL`.
pub fn scrape_url_tool_descriptor() -> ToolDescriptor {
    ToolDescriptor {
        name: "scrape_url".to_string(),
        description: "Scrape a public HTTP/HTTPS URL into clean markdown or structured formats. Enforces SSRF validation (blocks private/loopback/link-local hosts) and bounded output caps.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "format": "uri",
                    "pattern": "^https?://",
                    "description": "Public HTTP/HTTPS URL to scrape (SSRF-validated; private IPs blocked)"
                },
                "formats": {
                    "type": "array",
                    "items": { "type": "string", "enum": ["markdown", "html", "links"] },
                    "default": ["markdown"],
                    "description": "Output formats to extract (default: ['markdown'])"
                },
                "max_chars": {
                    "type": "integer",
                    "default": 12000,
                    "maximum": 24000,
                    "description": "Maximum characters returned to preserve harness context budget (default: 12000, max: 24000)"
                }
            },
            "required": ["url"]
        }),
    }
}

/// Returns the canonical JSON Schema [`ToolDescriptor`] for `map_site`
/// matching `src/data/tool_sources.py::MAP_SITE_TOOL`.
pub fn map_site_tool_descriptor() -> ToolDescriptor {
    ToolDescriptor {
        name: "map_site".to_string(),
        description: "Discover and return bounded links from a public HTTP/HTTPS site root or documentation prefix. Enforces SSRF validation and bounded result limits.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "format": "uri",
                    "pattern": "^https?://",
                    "description": "Public HTTP/HTTPS base URL to map (SSRF-validated; private IPs blocked)"
                },
                "search": {
                    "type": "string",
                    "description": "Optional keyword filter to narrow discovered URLs"
                },
                "limit": {
                    "type": "integer",
                    "default": 50,
                    "maximum": 200,
                    "description": "Maximum number of URLs to return (default: 50, max: 200)"
                }
            },
            "required": ["url"]
        }),
    }
}

/// Returns the canonical JSON Schema [`ToolDescriptor`] for `extract_structured`
/// matching `src/data/tool_sources.py::EXTRACT_STRUCTURED_TOOL`.
pub fn extract_structured_tool_descriptor() -> ToolDescriptor {
    ToolDescriptor {
        name: "extract_structured".to_string(),
        description: "Extract schema-validated structured JSON fields from a public HTTP/HTTPS URL. Enforces SSRF validation (HTTP/HTTPS public hosts only) and bounded output caps.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "format": "uri",
                    "pattern": "^https?://",
                    "description": "Public HTTP/HTTPS URL to extract structured data from (SSRF-validated)"
                },
                "schema": {
                    "type": "object",
                    "description": "JSON Schema object defining the structured fields to extract"
                },
                "prompt": {
                    "type": "string",
                    "description": "Optional extraction instructions guiding field selection"
                },
                "max_chars": {
                    "type": "integer",
                    "default": 12000,
                    "maximum": 24000,
                    "description": "Maximum characters of extracted JSON payload (default: 12000, max: 24000)"
                }
            },
            "required": ["url", "schema"]
        }),
    }
}

/// Returns all three Firecrawl tool descriptors (`scrape_url`, `map_site`, `extract_structured`).
pub fn firecrawl_tool_descriptors() -> Vec<ToolDescriptor> {
    vec![
        scrape_url_tool_descriptor(),
        map_site_tool_descriptor(),
        extract_structured_tool_descriptor(),
    ]
}

fn tool_error_envelope(err: &ToolError) -> (Value, bool) {
    let error_code = match err {
        ToolError::Configuration(_) => "provider_not_configured",
        ToolError::SsrfBlocked { .. } => "ssrf_blocked",
        ToolError::InvalidArgument(_) => "invalid_arguments",
        ToolError::Timeout(_) => "tool_timeout",
        ToolError::HttpError { .. } => "upstream_http_error",
        ToolError::DecodeError { .. } => "upstream_decode_error",
        _ => "tool_error",
    };
    (
        json!({
            "is_error": true,
            "error_code": error_code,
            "error": err.to_string(),
        }),
        true,
    )
}

/// Executes a `scrape_url` tool call against `client`, returning `(output_json, is_error)`.
pub async fn execute_scrape_url(client: &FirecrawlClient, args: &Value) -> (Value, bool) {
    let Some(url) = args.get("url").and_then(|v| v.as_str()) else {
        return tool_error_envelope(&ToolError::InvalidArgument(
            "argument `url` must be a string".to_string(),
        ));
    };

    let formats = match args.get("formats") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(s) = item.as_str() else {
                    return tool_error_envelope(&ToolError::InvalidArgument(
                        "all elements of `formats` must be strings".to_string(),
                    ));
                };
                out.push(s.to_string());
            }
            out
        }
        Some(_) => {
            return tool_error_envelope(&ToolError::InvalidArgument(
                "argument `formats` must be an array of strings".to_string(),
            ));
        }
    };

    let max_chars = args
        .get("max_chars")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);

    let req = ScrapeUrlRequest {
        url: url.to_string(),
        formats,
        max_chars,
    };

    match client.scrape_url(&req).await {
        Ok(res) => (
            serde_json::to_value(res).unwrap_or_else(|_| json!({})),
            false,
        ),
        Err(err) => tool_error_envelope(&err),
    }
}

/// Executes a `map_site` tool call against `client`, returning `(output_json, is_error)`.
pub async fn execute_map_site(client: &FirecrawlClient, args: &Value) -> (Value, bool) {
    let Some(url) = args.get("url").and_then(|v| v.as_str()) else {
        return tool_error_envelope(&ToolError::InvalidArgument(
            "argument `url` must be a string".to_string(),
        ));
    };

    let search = args
        .get("search")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let limit = args
        .get("limit")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);

    let req = MapSiteRequest {
        url: url.to_string(),
        search,
        limit,
    };

    match client.map_site(&req).await {
        Ok(res) => (
            serde_json::to_value(res).unwrap_or_else(|_| json!({})),
            false,
        ),
        Err(err) => tool_error_envelope(&err),
    }
}

/// Executes an `extract_structured` tool call against `client`, returning `(output_json, is_error)`.
pub async fn execute_extract_structured(client: &FirecrawlClient, args: &Value) -> (Value, bool) {
    let Some(url) = args.get("url").and_then(|v| v.as_str()) else {
        return tool_error_envelope(&ToolError::InvalidArgument(
            "argument `url` must be a string".to_string(),
        ));
    };
    let Some(schema) = args.get("schema").filter(|v| v.is_object()).cloned() else {
        return tool_error_envelope(&ToolError::InvalidArgument(
            "argument `schema` must be a JSON Schema object".to_string(),
        ));
    };
    let prompt = args
        .get("prompt")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let max_chars = args
        .get("max_chars")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);

    let req = ExtractStructuredRequest {
        url: url.to_string(),
        schema,
        prompt,
        max_chars,
    };

    match client.extract_structured(&req).await {
        Ok(res) => (
            serde_json::to_value(res).unwrap_or_else(|_| json!({})),
            false,
        ),
        Err(err) => tool_error_envelope(&err),
    }
}

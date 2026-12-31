//! Opt-in web search and Firecrawl tool registry for `gorgon-tools`.
//!
//! Keeps web tools cleanly gated behind configured providers/credentials while
//! returning structured configuration errors if a tool is dispatched without
//! credentials.

use std::fmt;
use std::sync::Arc;

use serde_json::{json, Value};

use crate::firecrawl::{
    execute_extract_structured, execute_map_site, execute_scrape_url, firecrawl_tool_descriptors,
    FirecrawlClient,
};
use crate::search::{
    configured_search_provider_from_env, execute_web_search, web_search_tool_descriptor,
    SearchProvider,
};
use crate::ToolDescriptor;

/// Returns all 4 web tool descriptors (`web_search`, `scrape_url`, `map_site`, `extract_structured`).
pub fn all_web_tool_descriptors() -> Vec<ToolDescriptor> {
    let mut descriptors = vec![web_search_tool_descriptor()];
    descriptors.extend(firecrawl_tool_descriptors());
    descriptors
}

/// Registry and dispatcher for opt-in web search (`web_search`) and Firecrawl
/// extraction (`scrape_url`, `map_site`, `extract_structured`) tools.
#[derive(Clone, Default)]
pub struct WebToolRegistry {
    search_provider: Option<Arc<dyn SearchProvider>>,
    firecrawl: Option<Arc<FirecrawlClient>>,
}

impl fmt::Debug for WebToolRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WebToolRegistry")
            .field(
                "search_provider",
                &self.search_provider.as_ref().map(|p| p.provider_name()),
            )
            .field("has_firecrawl", &self.firecrawl.is_some())
            .finish()
    }
}

impl WebToolRegistry {
    /// Creates an empty [`WebToolRegistry`] with no providers enabled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`WebToolRegistry`] from environment variables, enabling only
    /// providers whose credentials are configured (`BRAVE_API_KEY` / Vertex AI Search
    /// env vars for search; `FIRECRAWL_API_KEY` for Firecrawl).
    pub fn from_env() -> Self {
        let search_provider = configured_search_provider_from_env();
        let fc = FirecrawlClient::from_env();
        let firecrawl = if fc.is_configured() {
            Some(Arc::new(fc))
        } else {
            None
        };
        Self {
            search_provider,
            firecrawl,
        }
    }

    /// Attaches a pluggable [`SearchProvider`] (enabling `web_search`).
    pub fn with_search_provider(mut self, provider: Arc<dyn SearchProvider>) -> Self {
        self.search_provider = Some(provider);
        self
    }

    /// Attaches a [`FirecrawlClient`] (enabling `scrape_url`, `map_site`, `extract_structured`).
    pub fn with_firecrawl(mut self, client: Arc<FirecrawlClient>) -> Self {
        self.firecrawl = Some(client);
        self
    }

    /// Returns the configured [`SearchProvider`], if any.
    pub fn search_provider(&self) -> Option<&Arc<dyn SearchProvider>> {
        self.search_provider.as_ref()
    }

    /// Returns the configured [`FirecrawlClient`], if any.
    pub fn firecrawl_client(&self) -> Option<&Arc<FirecrawlClient>> {
        self.firecrawl.as_ref()
    }

    /// Returns `true` if at least one web provider is configured.
    pub fn has_any_tools(&self) -> bool {
        self.search_provider.is_some() || self.firecrawl.is_some()
    }

    /// Returns descriptors for only the web tools enabled in this registry.
    pub fn descriptors(&self) -> Vec<ToolDescriptor> {
        let mut out = Vec::new();
        if self.search_provider.is_some() {
            out.push(web_search_tool_descriptor());
        }
        if self.firecrawl.is_some() {
            out.extend(firecrawl_tool_descriptors());
        }
        out
    }

    /// Returns `true` when `tool_name` is a known web tool handled by this registry.
    pub fn is_web_tool(tool_name: &str) -> bool {
        matches!(
            tool_name,
            "web_search" | "scrape_url" | "map_site" | "extract_structured"
        )
    }

    /// Dispatches a web tool call by name, returning `(output_json, is_error)`.
    ///
    /// When invoked without a configured provider/credentials, returns a clear
    /// structured configuration error envelope rather than panicking or making
    /// an unauthenticated network request.
    pub async fn dispatch(&self, tool_name: &str, args: &Value) -> (Value, bool) {
        match tool_name {
            "web_search" => match &self.search_provider {
                Some(provider) => execute_web_search(provider.as_ref(), args).await,
                None => (
                    json!({
                        "is_error": true,
                        "error_code": "provider_not_configured",
                        "error": "web_search is not configured. Set BRAVE_API_KEY (or GORGON_SEARCH_PROVIDER=vertex_ai with Vertex AI Search credentials) or inject a SearchProvider."
                    }),
                    true,
                ),
            },
            "scrape_url" => match &self.firecrawl {
                Some(client) => execute_scrape_url(client.as_ref(), args).await,
                None => firecrawl_unconfigured_error("scrape_url"),
            },
            "map_site" => match &self.firecrawl {
                Some(client) => execute_map_site(client.as_ref(), args).await,
                None => firecrawl_unconfigured_error("map_site"),
            },
            "extract_structured" => match &self.firecrawl {
                Some(client) => execute_extract_structured(client.as_ref(), args).await,
                None => firecrawl_unconfigured_error("extract_structured"),
            },
            unknown => (
                json!({
                    "is_error": true,
                    "error_code": "unknown_tool",
                    "error": format!("unknown web tool `{unknown}`")
                }),
                true,
            ),
        }
    }
}

fn firecrawl_unconfigured_error(tool_name: &str) -> (Value, bool) {
    (
        json!({
            "is_error": true,
            "error_code": "provider_not_configured",
            "error": format!("{tool_name} is not configured. Set FIRECRAWL_API_KEY (and optional FIRECRAWL_BASE_URL) or inject a FirecrawlClient.")
        }),
        true,
    )
}

"""Native web search discovery tool with pluggable SearchProvider interface (#366, #496).

Coding agents require web search capabilities to discover technical documentation,
API references, and error signatures without bloating model context with raw SERP markup.
This module implements the discovery stage of a two-stage web architecture (web_search
discovery -> fetch_web_page deep article extraction) with pluggable search providers:
- `BraveSearchClient` (Brave Search API)
- `GeminiAgentSearchClient` / `VertexAISearchClient` (Google Cloud Discovery Engine v1 REST API)

ABOVE THE SEAM — pure Python standard library (urllib, json) only, with optional lazy
`google.auth` ADC support. No hardware backend or mandatory third-party HTTP dependencies.
"""

from __future__ import annotations

import html
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

BRAVE_SEARCH_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"
DISCOVERY_ENGINE_GLOBAL_HOST = "https://discoveryengine.googleapis.com"
DEFAULT_SEARCH_PROVIDER = "brave"
DEFAULT_TIMEOUT_S = 5.0
DEFAULT_COUNT = 5
MAX_COUNT = 10
MAX_SNIPPET_CHARS = 300

_GCP_LOCATION_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$")
_DISCOVERY_PATH_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_QUERY_KEY_RE = re.compile(r"key=[^&\s]+")


def _clean_text(text: Any) -> str:
    """Strip HTML tags, unescape HTML entities, and normalize whitespace."""
    if text is None or text == "":
        return ""
    if not isinstance(text, str):
        text = str(text)
    # Strip HTML tags
    cleaned = re.sub(r"<[^>]+>", "", text)
    # Unescape HTML entities
    cleaned = html.unescape(cleaned)
    # Normalize multiple whitespace characters to single spaces
    return " ".join(cleaned.split())


def _validate_discovery_segment(name: str, value: str) -> str:
    """Validate and percent-encode a Discovery Engine resource path segment."""
    if value in (".", "..") or _DISCOVERY_PATH_SEGMENT_RE.match(value) is None:
        raise ValueError(
            f"Invalid Vertex AI Search {name} {value!r}: expected characters matching "
            "^[A-Za-z0-9._-]+$ (excluding '.' and '..')."
        )
    return urllib.parse.quote(value, safe="")


def _redact_secret(message: str, secret: str | None) -> str:
    """Redact explicit credential values and URL `key=...` query parameters from error strings."""
    redacted = message
    if secret:
        redacted = redacted.replace(secret, "[REDACTED]")
        encoded_secret = urllib.parse.quote(secret, safe="")
        if encoded_secret and encoded_secret != secret:
            redacted = redacted.replace(encoded_secret, "[REDACTED]")
    return _QUERY_KEY_RE.sub("key=[REDACTED]", redacted)


def distill_search_response(raw_response: Any, count: int = DEFAULT_COUNT) -> list[dict[str, str]]:
    """Distill raw Brave Search API response into compact, token-optimized JSON records.

    Strictly limits records to title, url, and snippet fields. Target payload < 400 tokens.
    """
    if not isinstance(raw_response, dict):
        return []

    web_obj = raw_response.get("web")
    if not isinstance(web_obj, dict):
        return []

    raw_results = web_obj.get("results")
    if not isinstance(raw_results, list):
        return []

    try:
        limit = max(1, min(int(count), MAX_COUNT))
    except (ValueError, TypeError):
        limit = DEFAULT_COUNT

    distilled: list[dict[str, str]] = []
    for item in raw_results[:limit]:
        if not isinstance(item, dict):
            continue

        title = _clean_text(item.get("title"))
        url = str(item.get("url") or "").strip()
        raw_snippet = item.get("description") or item.get("snippet") or ""
        snippet = _clean_text(raw_snippet)

        if len(snippet) > MAX_SNIPPET_CHARS:
            snippet = snippet[: MAX_SNIPPET_CHARS - 3].rstrip() + "..."

        distilled.append({
            "title": title,
            "url": url,
            "snippet": snippet,
        })

    return distilled


@dataclass
class SearchResult:
    """Structured search response supporting iteration, slicing, and string/json formatting."""

    records: list[dict[str, str]]
    error: str | None = None
    cached: bool = False
    summary: str | None = None

    @property
    def is_success(self) -> bool:
        """True if the search succeeded without error."""
        return self.error is None

    def to_json(self, indent: int | None = None) -> str:
        """Serialize search records (plus optional generative summary) or error to JSON string."""
        if self.error is not None:
            return json.dumps({"error": self.error})
        if self.summary:
            return json.dumps({"summary": self.summary, "results": self.records}, indent=indent)
        return json.dumps(self.records, indent=indent)

    def __str__(self) -> str:
        """Human- and LLM-readable representation of search results or error."""
        if self.error is not None:
            if self.error.startswith("Error:"):
                return self.error
            return f"Error: {self.error}"
        if self.summary:
            return json.dumps({"summary": self.summary, "results": self.records}, indent=2)
        return json.dumps(self.records, indent=2)

    def __iter__(self) -> Iterator[dict[str, str]]:
        return iter(self.records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, str]:
        return self.records[index]

    def __bool__(self) -> bool:
        return self.error is None and (len(self.records) > 0 or bool(self.summary))


@runtime_checkable
class SearchProvider(Protocol):
    """Runtime-checkable protocol for pluggable web search discovery providers."""

    def search(self, query: str, count: int = DEFAULT_COUNT) -> SearchResult:
        """Execute a web search query and return a structured SearchResult."""
        ...


class BraveSearchClient:
    """Client for Brave Search API with in-turn query caching, timeouts, and distillation."""

    def __init__(
        self,
        api_key: str | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        endpoint: str = BRAVE_SEARCH_ENDPOINT,
    ) -> None:
        raw_key = api_key if api_key is not None else os.environ.get("BRAVE_SEARCH_API_KEY", "")
        self.api_key = raw_key.strip()
        self.timeout_s = float(timeout_s)
        self.endpoint = endpoint
        self._cache: dict[tuple[str, int], SearchResult] = {}

    def clear_cache(self) -> None:
        """Clear query cache within the execution turn/session."""
        self._cache.clear()

    @property
    def cache_size(self) -> int:
        """Number of cached queries in this session."""
        return len(self._cache)

    def search(self, query: str, count: int = DEFAULT_COUNT) -> SearchResult:
        """Execute web search query against Brave Search API.

        Catches all network and serialization errors, returning descriptive
        error strings rather than raising unhandled exceptions.
        """
        if not query or not query.strip():
            return SearchResult(records=[], error="Search query cannot be empty.")

        q = query.strip()
        try:
            clamped_count = max(1, min(int(count), MAX_COUNT))
        except (ValueError, TypeError):
            clamped_count = DEFAULT_COUNT

        cache_key = (q.lower(), clamped_count)
        if cache_key in self._cache:
            cached_res = self._cache[cache_key]
            return SearchResult(
                records=list(cached_res.records),
                error=cached_res.error,
                cached=True,
            )

        if not self.api_key:
            return SearchResult(
                records=[],
                error="BRAVE_SEARCH_API_KEY is not set. Web search requires a Brave Search API key.",
            )

        params = urllib.parse.urlencode({"q": q, "count": clamped_count})
        url = f"{self.endpoint}?{params}"
        headers = {
            "Accept": "application/json",
            "X-Subscription-Token": self.api_key,
            "User-Agent": "monica-agent/1.0",
        }

        req = urllib.request.Request(url, headers=headers, method="GET")

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as response:
                raw_bytes = response.read()
                try:
                    payload = json.loads(raw_bytes.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError) as e:
                    return SearchResult(
                        records=[],
                        error=f"Failed to decode Brave search API response as JSON: {e}",
                    )

                records = distill_search_response(payload, count=clamped_count)
                result = SearchResult(records=records, error=None, cached=False)
                self._cache[cache_key] = result
                return result

        except urllib.error.HTTPError as e:
            if e.code == 401:
                detail = "authentication failed (HTTP 401): Invalid or unauthorized API key"
            elif e.code == 429:
                detail = "rate limit exceeded (HTTP 429): Too many search requests"
            else:
                detail = f"HTTP request failed with status code {e.code}: {e.reason}"
            return SearchResult(records=[], error=f"Brave search API {detail}")

        except TimeoutError:
            return SearchResult(
                records=[],
                error=f"Brave search request timed out after {self.timeout_s}s for query: {q!r}",
            )

        except urllib.error.URLError as e:
            if "timed out" in str(e.reason).lower():
                return SearchResult(
                    records=[],
                    error=f"Brave search request timed out after {self.timeout_s}s for query: {q!r}",
                )
            return SearchResult(
                records=[],
                error=f"Brave search network error: {e.reason}",
            )

        except OSError as e:
            return SearchResult(
                records=[],
                error=f"Unexpected search OS/network error: {e}",
            )


def distill_vertex_search_response(
    raw_response: Any,
    count: int = DEFAULT_COUNT,
) -> tuple[list[dict[str, str]], str | None]:
    """Distill Google Cloud Discovery Engine v1 `:search` response into compact records + optional summary."""
    if not isinstance(raw_response, dict):
        return [], None

    try:
        limit = max(1, min(int(count), MAX_COUNT))
    except (ValueError, TypeError):
        limit = DEFAULT_COUNT

    raw_results = raw_response.get("results")
    distilled: list[dict[str, str]] = []
    if isinstance(raw_results, list):
        for item in raw_results[:limit]:
            if not isinstance(item, dict):
                continue
            doc = item.get("document") if isinstance(item.get("document"), dict) else {}
            derived = (
                doc.get("derivedStructData")
                if isinstance(doc.get("derivedStructData"), dict)
                else {}
            )
            struct = doc.get("structData") if isinstance(doc.get("structData"), dict) else {}

            title = _clean_text(derived.get("title") or struct.get("title") or doc.get("name"))
            url = str(
                derived.get("link")
                or derived.get("url")
                or struct.get("url")
                or struct.get("link")
                or ""
            ).strip()

            raw_snippet = ""
            snippets = derived.get("snippets")
            if isinstance(snippets, list) and snippets and isinstance(snippets[0], dict):
                raw_snippet = snippets[0].get("snippet") or snippets[0].get("htmlSnippet") or ""
            if not raw_snippet:
                answers = derived.get("extractive_answers")
                if isinstance(answers, list) and answers and isinstance(answers[0], dict):
                    raw_snippet = answers[0].get("content") or ""
            if not raw_snippet:
                raw_snippet = (
                    derived.get("htmlSnippet")
                    or struct.get("snippet")
                    or struct.get("description")
                    or ""
                )

            snippet = _clean_text(raw_snippet)
            if len(snippet) > MAX_SNIPPET_CHARS:
                snippet = snippet[: MAX_SNIPPET_CHARS - 3].rstrip() + "..."

            distilled.append({
                "title": title,
                "url": url,
                "snippet": snippet,
            })

    summary: str | None = None
    summary_obj = raw_response.get("summary")
    if isinstance(summary_obj, dict):
        cleaned_summary = _clean_text(summary_obj.get("summaryText"))
        if cleaned_summary:
            summary = cleaned_summary

    return distilled, summary


def _resolve_adc_token() -> str | None:
    """Lazily resolve a Google Cloud ADC bearer token if optional `google.auth` is installed."""
    try:
        import google.auth  # type: ignore[import-not-found]
        from google.auth.transport.requests import Request as GoogleAuthRequest  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        if not getattr(creds, "valid", False) or not getattr(creds, "token", None):
            creds.refresh(GoogleAuthRequest())
        token = getattr(creds, "token", None)
        return str(token).strip() if token else None
    except Exception:  # noqa: BLE001
        return None


class GeminiAgentSearchClient:
    """Google Cloud Vertex AI Search / Gemini Agent Search client (Discovery Engine v1 REST).

    Uses pure stdlib `urllib.request` with injectable HTTP transport and token provider.
    Supports global and regional endpoints, `data_store_id` or `engine_id` targets,
    bearer token / API key / optional lazy ADC auth, and response distillation.
    """

    def __init__(
        self,
        *,
        project_id: str | None = None,
        location: str | None = None,
        collection: str | None = None,
        data_store_id: str | None = None,
        engine_id: str | None = None,
        serving_config: str | None = None,
        access_token: str | None = None,
        api_key: str | None = None,
        token_provider: Callable[[], str | None] | None = None,
        transport: Callable[[urllib.request.Request, float], bytes] | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        include_summary: bool = True,
    ) -> None:
        raw_project = (
            project_id
            if project_id is not None
            else (
                os.environ.get("VERTEX_AI_SEARCH_PROJECT_ID")
                or os.environ.get("GOOGLE_CLOUD_PROJECT")
                or ""
            )
        )
        raw_location = (
            location
            if location is not None
            else (os.environ.get("VERTEX_AI_SEARCH_LOCATION") or "global")
        )
        raw_collection = (
            collection
            if collection is not None
            else (os.environ.get("VERTEX_AI_SEARCH_COLLECTION") or "default_collection")
        )
        raw_data_store = (
            data_store_id
            if data_store_id is not None
            else os.environ.get("VERTEX_AI_SEARCH_DATA_STORE_ID")
        )
        raw_engine = (
            engine_id
            if engine_id is not None
            else os.environ.get("VERTEX_AI_SEARCH_ENGINE_ID")
        )
        raw_serving = (
            serving_config
            if serving_config is not None
            else (os.environ.get("VERTEX_AI_SEARCH_SERVING_CONFIG") or "default_search")
        )

        self.project_id = raw_project.strip()
        self.location = raw_location.strip().lower() or "global"
        self.collection = raw_collection.strip() or "default_collection"
        self.data_store_id = raw_data_store.strip() if raw_data_store else None
        self.engine_id = raw_engine.strip() if raw_engine else None
        self.serving_config = raw_serving.strip() or "default_search"
        self.access_token = access_token.strip() if access_token else None
        self.api_key = api_key.strip() if api_key else None
        self.token_provider = token_provider
        self.transport = transport
        self.timeout_s = float(timeout_s)
        self.include_summary = bool(include_summary)
        self._cache: dict[tuple[str, int], SearchResult] = {}

    def clear_cache(self) -> None:
        """Clear in-turn query cache."""
        self._cache.clear()

    @property
    def cache_size(self) -> int:
        """Number of cached queries in this session."""
        return len(self._cache)

    def build_endpoint_url(self) -> str:
        """Build the Discovery Engine v1 `:search` endpoint URL, validating required identifiers."""
        if not self.project_id:
            raise ValueError(
                "Vertex AI Search requires project_id (set VERTEX_AI_SEARCH_PROJECT_ID or GOOGLE_CLOUD_PROJECT)."
            )
        if not self.engine_id and not self.data_store_id:
            raise ValueError(
                "Vertex AI Search requires either data_store_id or engine_id "
                "(set VERTEX_AI_SEARCH_DATA_STORE_ID or VERTEX_AI_SEARCH_ENGINE_ID)."
            )
        if _GCP_LOCATION_RE.match(self.location) is None:
            raise ValueError(
                f"Invalid Vertex AI Search location {self.location!r}: expected lowercase GCP location "
                "matching ^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$."
            )

        safe_project = _validate_discovery_segment("project_id", self.project_id)
        safe_location = urllib.parse.quote(self.location, safe="")
        safe_collection = _validate_discovery_segment("collection", self.collection)
        safe_serving = _validate_discovery_segment("serving_config", self.serving_config)

        if self.engine_id:
            safe_engine = _validate_discovery_segment("engine_id", self.engine_id)
            target_segment = f"engines/{safe_engine}"
        else:
            assert self.data_store_id is not None
            safe_data_store = _validate_discovery_segment("data_store_id", self.data_store_id)
            target_segment = f"dataStores/{safe_data_store}"

        host = (
            DISCOVERY_ENGINE_GLOBAL_HOST
            if self.location == "global"
            else f"https://{self.location}-discoveryengine.googleapis.com"
        )
        return (
            f"{host}/v1/projects/{safe_project}/locations/{safe_location}"
            f"/collections/{safe_collection}/{target_segment}"
            f"/servingConfigs/{safe_serving}:search"
        )

    def _resolve_auth(self) -> tuple[str | None, str | None]:
        """Resolve credentials in priority order: token_provider -> env/explicit bearer -> API key -> optional ADC."""
        if self.token_provider is not None:
            tok = self.token_provider()
            if tok and str(tok).strip():
                return "bearer", str(tok).strip()

        env_token = (
            self.access_token
            or os.environ.get("GOOGLE_CLOUD_ACCESS_TOKEN", "").strip()
            or os.environ.get("VERTEX_AI_SEARCH_ACCESS_TOKEN", "").strip()
        )
        if env_token:
            return "bearer", env_token

        env_key = self.api_key or os.environ.get("VERTEX_AI_SEARCH_API_KEY", "").strip()
        if env_key:
            return "api_key", env_key

        adc_token = _resolve_adc_token()
        if adc_token:
            return "bearer", adc_token

        return None, None

    def search(self, query: str, count: int = DEFAULT_COUNT) -> SearchResult:
        """Execute search query against Google Cloud Discovery Engine v1 REST API."""
        if not query or not query.strip():
            return SearchResult(records=[], error="Search query cannot be empty.")

        q = query.strip()
        try:
            clamped_count = max(1, min(int(count), MAX_COUNT))
        except (ValueError, TypeError):
            clamped_count = DEFAULT_COUNT

        cache_key = (q.lower(), clamped_count)
        if cache_key in self._cache:
            cached_res = self._cache[cache_key]
            return SearchResult(
                records=list(cached_res.records),
                error=cached_res.error,
                cached=True,
                summary=cached_res.summary,
            )

        try:
            url = self.build_endpoint_url()
        except ValueError as e:
            return SearchResult(records=[], error=_redact_secret(str(e), self.api_key or self.access_token))

        try:
            auth_kind, auth_value = self._resolve_auth()
        except Exception as e:  # noqa: BLE001
            err_msg = _redact_secret(
                f"Vertex AI Search credential resolution failed: {e}",
                self.api_key or self.access_token,
            )
            if self.access_token:
                err_msg = _redact_secret(err_msg, self.access_token)
            return SearchResult(records=[], error=err_msg)

        if not auth_kind or not auth_value:
            return SearchResult(
                records=[],
                error=(
                    "Vertex AI Search credentials are not configured. Set GOOGLE_CLOUD_ACCESS_TOKEN, "
                    "VERTEX_AI_SEARCH_ACCESS_TOKEN, VERTEX_AI_SEARCH_API_KEY, provide token_provider, "
                    "or configure Application Default Credentials (google.auth)."
                ),
            )

        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "gorgon-agent/1.0",
        }
        if auth_kind == "bearer":
            headers["Authorization"] = f"Bearer {auth_value}"
        elif auth_kind == "api_key":
            url = f"{url}?{urllib.parse.urlencode({'key': auth_value})}"

        body: dict[str, Any] = {
            "query": q,
            "pageSize": clamped_count,
            "contentSearchSpec": {
                "snippetSpec": {"returnSnippet": True},
            },
        }
        if self.include_summary:
            body["contentSearchSpec"]["summarySpec"] = {
                "summaryResultCount": min(clamped_count, 5),
                "includeCitations": True,
            }

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            if self.transport is not None:
                raw_bytes = self.transport(req, self.timeout_s)
            else:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as response:
                    raw_bytes = response.read()

            try:
                payload = json.loads(raw_bytes.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                return SearchResult(
                    records=[],
                    error=_redact_secret(
                        f"Failed to decode Vertex AI Search API response as JSON: {e}",
                        auth_value,
                    ),
                )

            records, summary = distill_vertex_search_response(payload, count=clamped_count)
            result = SearchResult(records=records, error=None, cached=False, summary=summary)
            self._cache[cache_key] = result
            return result

        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                detail = f"authentication/authorization failed (HTTP {e.code}): Invalid or unauthorized credentials"
            elif e.code == 429:
                detail = "rate limit exceeded (HTTP 429): Too many search requests"
            else:
                detail = f"HTTP request failed with status code {e.code}: {e.reason}"
            return SearchResult(
                records=[],
                error=_redact_secret(f"Vertex AI Search API {detail}", auth_value),
            )

        except TimeoutError:
            return SearchResult(
                records=[],
                error=_redact_secret(
                    f"Vertex AI Search request timed out after {self.timeout_s}s for query: {q!r}",
                    auth_value,
                ),
            )

        except urllib.error.URLError as e:
            if "timed out" in str(e.reason).lower():
                return SearchResult(
                    records=[],
                    error=_redact_secret(
                        f"Vertex AI Search request timed out after {self.timeout_s}s for query: {q!r}",
                        auth_value,
                    ),
                )
            return SearchResult(
                records=[],
                error=_redact_secret(f"Vertex AI Search network error: {e.reason}", auth_value),
            )

        except OSError as e:
            return SearchResult(
                records=[],
                error=_redact_secret(
                    f"Unexpected Vertex AI Search OS/network error: {e}",
                    auth_value,
                ),
            )


VertexAISearchClient = GeminiAgentSearchClient


def create_search_provider(
    provider: str | None = None,
    **kwargs: Any,
) -> SearchProvider:
    """Instantiate a SearchProvider from an explicit name or `GORGON_SEARCH_PROVIDER`.

    Supported provider names: `brave` (default), `gemini_agent`, `vertex_ai`.
    """
    selected = (
        provider
        if provider is not None
        else os.environ.get("GORGON_SEARCH_PROVIDER", DEFAULT_SEARCH_PROVIDER)
    ).strip().lower()

    if selected in ("", "brave"):
        return BraveSearchClient(**kwargs)
    if selected in ("gemini_agent", "vertex_ai"):
        return GeminiAgentSearchClient(**kwargs)
    raise ValueError(
        f"Unknown search provider {selected!r}: expected 'brave', 'gemini_agent', or 'vertex_ai'"
    )


def web_search(
    query: str,
    count: int = DEFAULT_COUNT,
    *,
    search_provider: SearchProvider | None = None,
    client: SearchProvider | None = None,
    api_key: str | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> str:
    """Execute a web search discovery query and return distilled JSON or error string.

    Designed for direct registration as an agent harness tool handler.
    """
    provider: SearchProvider = (
        search_provider
        or client
        or (
            BraveSearchClient(api_key=api_key, timeout_s=timeout_s)
            if api_key is not None
            else create_search_provider(timeout_s=timeout_s)
        )
    )
    res = provider.search(query, count=count)
    return str(res)

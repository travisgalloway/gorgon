"""Tests for native agent web search discovery tool and Brave provider (#366)."""

from __future__ import annotations

import io
import json
import urllib.error
from unittest.mock import MagicMock, patch

from src.agent.search import (
    BRAVE_SEARCH_ENDPOINT,
    MAX_SNIPPET_CHARS,
    BraveSearchClient,
    distill_search_response,
    web_search,
)
from src.data.tool_sources import WEB_SEARCH_TOOL, validate_call_against_tools

# --------------------------------------------------------------------------- #
# Schema Definition & Validation
# --------------------------------------------------------------------------- #

def test_web_search_schema_structure():
    """Verify web_search schema definition in tool_sources.py."""
    assert WEB_SEARCH_TOOL["name"] == "web_search"
    assert "description" in WEB_SEARCH_TOOL
    params = WEB_SEARCH_TOOL["parameters"]
    assert params["type"] == "object"
    assert "query" in params["required"]
    assert "count" not in params["required"]

    props = params["properties"]
    assert props["query"]["type"] == "string"
    assert props["count"]["type"] == "integer"
    assert props["count"]["default"] == 5
    assert props["count"]["maximum"] == 10


def test_web_search_schema_validation():
    """Verify tool call validation against WEB_SEARCH_TOOL."""
    tools = [WEB_SEARCH_TOOL]

    # Valid call with only required query
    assert validate_call_against_tools(
        {"name": "web_search", "arguments": {"query": "python asyncio"}},
        tools,
    )

    # Valid call with optional count
    assert validate_call_against_tools(
        {"name": "web_search", "arguments": {"query": "mlx mamba hybrid", "count": 3}},
        tools,
    )

    # Invalid: missing required query parameter
    assert not validate_call_against_tools(
        {"name": "web_search", "arguments": {"count": 5}},
        tools,
    )

    # Invalid: wrong tool name
    assert not validate_call_against_tools(
        {"name": "unknown_tool", "arguments": {"query": "test"}},
        tools,
    )

    # Invalid: non-dict arguments
    assert not validate_call_against_tools(
        {"name": "web_search", "arguments": "invalid"},
        tools,
    )


# --------------------------------------------------------------------------- #
# Distilled Output Formatting & Token Optimization
# --------------------------------------------------------------------------- #

def _make_mock_brave_payload():
    return {
        "query": {"original": "python asyncio tutorial"},
        "web": {
            "results": [
                {
                    "title": "Async IO in <b>Python</b>: A Complete Walkthrough",
                    "url": "https://example.com/async-io",
                    "description": "An in-depth &amp; practical look at the <b>asyncio</b> library.",
                    "age": "2 years ago",
                    "page_age": "2024-01-01",
                    "family_friendly": True,
                    "extra_snippets": ["extra context that should be stripped"],
                },
                {
                    "title": "Python Documentation: asyncio",
                    "url": "https://docs.python.org/3/library/asyncio.html",
                    "description": "asyncio is a library to write concurrent code using the async/await syntax.",
                    "thumbnail": {"src": "https://example.com/thumb.png"},
                    "profile": {"name": "Python Docs"},
                },
                {
                    "title": "Long Snippet Entry",
                    "url": "https://example.com/long",
                    "description": "Word " * 100,  # exceeds MAX_SNIPPET_CHARS
                },
            ]
        },
    }


def test_distill_search_response_strict_keys():
    """Distilled records strictly contain ONLY title, url, and snippet."""
    payload = _make_mock_brave_payload()
    records = distill_search_response(payload, count=5)

    assert len(records) == 3
    for r in records:
        assert set(r.keys()) == {"title", "url", "snippet"}
        assert "age" not in r
        assert "page_age" not in r
        assert "family_friendly" not in r
        assert "extra_snippets" not in r
        assert "thumbnail" not in r
        assert "profile" not in r


def test_distill_search_response_html_stripping_and_unescaping():
    """HTML tags are stripped and entities unescaped in title and snippet."""
    payload = _make_mock_brave_payload()
    records = distill_search_response(payload, count=5)

    first = records[0]
    assert first["title"] == "Async IO in Python: A Complete Walkthrough"
    assert "<b>" not in first["title"]
    assert first["snippet"] == "An in-depth & practical look at the asyncio library."
    assert "&amp;" not in first["snippet"]
    assert "<b>" not in first["snippet"]


def test_distill_search_response_snippet_truncation():
    """Overly long snippets are truncated with trailing ellipsis."""
    payload = _make_mock_brave_payload()
    records = distill_search_response(payload, count=5)

    long_entry = records[2]
    assert len(long_entry["snippet"]) <= MAX_SNIPPET_CHARS
    assert long_entry["snippet"].endswith("...")


def test_distill_search_response_token_budget():
    """Distilled payload for 5 results comfortably fits under 400 tokens."""
    # 5 representative results
    items = []
    for i in range(5):
        items.append({
            "title": f"Technical Document {i}: Deep Architecture Overview",
            "url": f"https://example.org/docs/arch-{i}",
            "description": f"Detailed documentation describing component {i} and its interface specifications.",
        })
    payload = {"web": {"results": items}}
    records = distill_search_response(payload, count=5)
    json_str = json.dumps(records)

    # 1 token ~= 4 chars rule of thumb; target payload < 400 tokens (< ~1600 chars)
    assert len(json_str) < 1200
    # Word count estimation: ~1.3 tokens per word
    total_words = sum(len(r["title"].split()) + len(r["snippet"].split()) for r in records)
    assert total_words < 250


def test_distill_search_response_edge_cases():
    """Handles malformed or empty payloads gracefully."""
    assert distill_search_response(None) == []
    assert distill_search_response({}) == []
    assert distill_search_response({"web": {}}) == []
    assert distill_search_response({"web": {"results": "not_a_list"}}) == []
    assert distill_search_response({"web": {"results": []}}) == []
    assert distill_search_response("raw_string") == []


# --------------------------------------------------------------------------- #
# BraveSearchClient & Mock Network Calls
# --------------------------------------------------------------------------- #

def test_missing_api_key_handling(monkeypatch):
    """Missing BRAVE_SEARCH_API_KEY returns descriptive error without exceptions."""
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    client = BraveSearchClient(api_key=None)

    result = client.search("python")
    assert not result.is_success
    assert "BRAVE_SEARCH_API_KEY is not set" in result.error
    assert len(result.records) == 0
    assert "Error:" in str(result)


def test_empty_query_handling():
    """Empty or whitespace-only query returns descriptive error without network call."""
    client = BraveSearchClient(api_key="test-key")
    with patch("urllib.request.urlopen") as mock_urlopen:
        res1 = client.search("")
        res2 = client.search("   ")
        mock_urlopen.assert_not_called()

    assert not res1.is_success
    assert "Search query cannot be empty" in res1.error
    assert not res2.is_success


def test_successful_search_request():
    """Successful search executes HTTP GET with auth header and distill results."""
    mock_payload = _make_mock_brave_payload()
    json_bytes = json.dumps(mock_payload).encode("utf-8")

    mock_response = MagicMock()
    mock_response.read.return_value = json_bytes
    mock_response.__enter__.return_value = mock_response

    client = BraveSearchClient(api_key="test-secret-key")

    with patch("urllib.request.urlopen", return_value=mock_response) as mock_urlopen:
        result = client.search("python asyncio", count=2)

        assert mock_urlopen.call_count == 1
        req = mock_urlopen.call_args[0][0]
        assert req.get_header("X-subscription-token") == "test-secret-key"
        assert req.get_header("Accept") == "application/json"
        assert req.full_url.startswith(BRAVE_SEARCH_ENDPOINT)
        assert "q=python+asyncio" in req.full_url
        assert "count=2" in req.full_url

    assert result.is_success
    assert len(result) == 2
    assert result[0]["title"] == "Async IO in Python: A Complete Walkthrough"
    assert result[0]["url"] == "https://example.com/async-io"
    assert not result.cached


def test_in_turn_caching_and_deduplication():
    """Identical queries within a session are served from cache without network calls."""
    mock_payload = _make_mock_brave_payload()
    json_bytes = json.dumps(mock_payload).encode("utf-8")

    mock_response = MagicMock()
    mock_response.read.return_value = json_bytes
    mock_response.__enter__.return_value = mock_response

    client = BraveSearchClient(api_key="test-key")

    with patch("urllib.request.urlopen", return_value=mock_response) as mock_urlopen:
        # First query
        res1 = client.search("Python AsyncIO", count=3)
        assert mock_urlopen.call_count == 1
        assert not res1.cached

        # Repeated identical query (normalized case)
        res2 = client.search("python asyncio", count=3)
        assert mock_urlopen.call_count == 1  # No additional network call
        assert res2.cached
        assert len(res2) == len(res1)
        assert res2[0]["title"] == res1[0]["title"]

        # Different query executes network call
        res3 = client.search("python multiprocessing", count=3)
        assert mock_urlopen.call_count == 2
        assert not res3.cached

        # Clear cache and retry first query
        client.clear_cache()
        assert client.cache_size == 0
        res4 = client.search("python asyncio", count=3)
        assert mock_urlopen.call_count == 3
        assert not res4.cached


def test_timeout_abort_handling():
    """Request timeout aborts gracefully and returns descriptive error string."""
    client = BraveSearchClient(api_key="test-key", timeout_s=5.0)

    with patch("urllib.request.urlopen", side_effect=TimeoutError("The read operation timed out")):
        result = client.search("slow query")

    assert not result.is_success
    assert "timed out after 5.0s" in result.error
    assert len(result) == 0
    assert "Error:" in str(result)


def test_url_error_timeout_handling():
    """URLError wrapping a timeout also returns descriptive error string."""
    client = BraveSearchClient(api_key="test-key", timeout_s=5.0)

    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("timed out")):
        result = client.search("slow query")

    assert not result.is_success
    assert "timed out after 5.0s" in result.error


def test_http_401_unauthorized_handling():
    """HTTP 401 returns descriptive authentication error."""
    client = BraveSearchClient(api_key="bad-key")
    http_err = urllib.error.HTTPError(
        url="https://api.search.brave.com/res/v1/web/search",
        code=401,
        msg="Unauthorized",
        hdrs={},
        fp=io.BytesIO(b""),
    )

    with patch("urllib.request.urlopen", side_effect=http_err):
        result = client.search("query")

    assert not result.is_success
    assert "401" in result.error
    assert "authentication failed" in result.error


def test_http_429_rate_limit_handling():
    """HTTP 429 returns descriptive rate limit error."""
    client = BraveSearchClient(api_key="test-key")
    http_err = urllib.error.HTTPError(
        url="https://api.search.brave.com/res/v1/web/search",
        code=429,
        msg="Too Many Requests",
        hdrs={},
        fp=io.BytesIO(b""),
    )

    with patch("urllib.request.urlopen", side_effect=http_err):
        result = client.search("query")

    assert not result.is_success
    assert "429" in result.error
    assert "rate limit exceeded" in result.error


def test_malformed_json_response_handling():
    """Non-JSON response bytes return descriptive decode error."""
    client = BraveSearchClient(api_key="test-key")
    mock_response = MagicMock()
    mock_response.read.return_value = b"<!DOCTYPE html><html>502 Bad Gateway</html>"
    mock_response.__enter__.return_value = mock_response

    with patch("urllib.request.urlopen", return_value=mock_response):
        result = client.search("query")

    assert not result.is_success
    assert "Failed to decode Brave search API response as JSON" in result.error


def test_count_clamping():
    """Count argument is clamped between 1 and MAX_COUNT (10)."""
    mock_payload = _make_mock_brave_payload()
    json_bytes = json.dumps(mock_payload).encode("utf-8")
    mock_response = MagicMock()
    mock_response.read.return_value = json_bytes
    mock_response.__enter__.return_value = mock_response

    client = BraveSearchClient(api_key="test-key")

    with patch("urllib.request.urlopen", return_value=mock_response) as mock_urlopen:
        # Zero or negative clamped to 1
        client.search("test", count=0)
        req = mock_urlopen.call_args[0][0]
        assert "count=1" in req.full_url

        # Greater than 10 clamped to 10
        client.search("test2", count=25)
        req = mock_urlopen.call_args[0][0]
        assert "count=10" in req.full_url


# --------------------------------------------------------------------------- #
# Tool Wrapper (web_search)
# --------------------------------------------------------------------------- #

def test_web_search_helper_success():
    """web_search helper returns formatted JSON string on success."""
    mock_payload = _make_mock_brave_payload()
    json_bytes = json.dumps(mock_payload).encode("utf-8")
    mock_response = MagicMock()
    mock_response.read.return_value = json_bytes
    mock_response.__enter__.return_value = mock_response

    with patch("urllib.request.urlopen", return_value=mock_response):
        output = web_search("python", count=1, api_key="test-key")

    assert isinstance(output, str)
    parsed = json.loads(output)
    assert isinstance(parsed, list)
    assert len(parsed) == 1
    assert parsed[0]["title"] == "Async IO in Python: A Complete Walkthrough"


def test_web_search_helper_error():
    """web_search helper returns descriptive error string on failure."""
    output = web_search("python", api_key="")
    assert isinstance(output, str)
    assert output.startswith("Error:")
    assert "BRAVE_SEARCH_API_KEY is not set" in output


# --------------------------------------------------------------------------- #
# Pluggable SearchProvider & Gemini Agent Search / Vertex AI Search (#496)
# --------------------------------------------------------------------------- #

def test_search_provider_protocol_and_search_result_summary():
    from src.agent import (
        GeminiAgentSearchClient,
        SearchProvider,
        SearchResult,
        VertexAISearchClient,
    )

    assert VertexAISearchClient is GeminiAgentSearchClient
    assert isinstance(BraveSearchClient(api_key="k"), SearchProvider)
    assert isinstance(GeminiAgentSearchClient(project_id="p", data_store_id="ds"), SearchProvider)

    # Backward compatibility: summary=None serializes as JSON list
    res_no_summary = SearchResult(records=[{"title": "T", "url": "https://a.test", "snippet": "S"}])
    assert json.loads(res_no_summary.to_json()) == [{"title": "T", "url": "https://a.test", "snippet": "S"}]
    assert json.loads(str(res_no_summary)) == [{"title": "T", "url": "https://a.test", "snippet": "S"}]

    # With summary: serializes summary + results
    res_summary = SearchResult(
        records=[{"title": "T", "url": "https://a.test", "snippet": "S"}],
        summary="Concise generative summary.",
    )
    parsed = json.loads(res_summary.to_json())
    assert parsed["summary"] == "Concise generative summary."
    assert parsed["results"] == [{"title": "T", "url": "https://a.test", "snippet": "S"}]
    assert json.loads(str(res_summary)) == parsed


def test_custom_search_provider_plugs_into_web_search():
    from src.agent.search import SearchProvider, SearchResult

    calls: list[tuple[str, int]] = []

    class CustomProvider:
        def search(self, query: str, count: int = 5) -> SearchResult:
            calls.append((query, count))
            return SearchResult(
                records=[{"title": "Custom", "url": "https://custom.test", "snippet": f"Hit for {query}"}]
            )

    custom = CustomProvider()
    assert isinstance(custom, SearchProvider)
    with patch("src.agent.search.BraveSearchClient") as mock_brave:
        out = web_search("gorgon moe", count=3, search_provider=custom)
        mock_brave.assert_not_called()

    assert calls == [("gorgon moe", 3)]
    parsed = json.loads(out)
    assert parsed[0]["title"] == "Custom"


def test_vertex_endpoint_url_global_regional_and_validation(monkeypatch):
    import pytest

    from src.agent.search import GeminiAgentSearchClient

    for env in (
        "VERTEX_AI_SEARCH_PROJECT_ID",
        "GOOGLE_CLOUD_PROJECT",
        "VERTEX_AI_SEARCH_DATA_STORE_ID",
        "VERTEX_AI_SEARCH_ENGINE_ID",
        "VERTEX_AI_SEARCH_LOCATION",
    ):
        monkeypatch.delenv(env, raising=False)

    # Global data store
    c_global = GeminiAgentSearchClient(project_id="proj-1", location="global", data_store_id="ds-1")
    assert c_global.build_endpoint_url() == (
        "https://discoveryengine.googleapis.com/v1/projects/proj-1/locations/global"
        "/collections/default_collection/dataStores/ds-1/servingConfigs/default_search:search"
    )

    # Regional engine
    c_us = GeminiAgentSearchClient(project_id="proj-1", location="us", engine_id="eng-42")
    assert c_us.build_endpoint_url() == (
        "https://us-discoveryengine.googleapis.com/v1/projects/proj-1/locations/us"
        "/collections/default_collection/engines/eng-42/servingConfigs/default_search:search"
    )

    c_eu = GeminiAgentSearchClient(project_id="proj-1", location="eu", data_store_id="ds-eu")
    assert c_eu.build_endpoint_url().startswith("https://eu-discoveryengine.googleapis.com/v1/")

    # Missing project_id or target identifier rejected cleanly without HTTP call
    called = False

    def fail_transport(_req, _timeout):
        nonlocal called
        called = True
        return b"{}"

    c_no_target = GeminiAgentSearchClient(project_id="proj-1", transport=fail_transport)
    with pytest.raises(ValueError, match="data_store_id or engine_id"):
        c_no_target.build_endpoint_url()
    res_no_target = c_no_target.search("hello")
    assert not res_no_target.is_success
    assert "data_store_id or engine_id" in (res_no_target.error or "")
    assert not called

    c_no_proj = GeminiAgentSearchClient(data_store_id="ds-1", transport=fail_transport)
    with pytest.raises(ValueError, match="project_id"):
        c_no_proj.build_endpoint_url()
    res_no_proj = c_no_proj.search("hello")
    assert not res_no_proj.is_success
    assert "project_id" in (res_no_proj.error or "")
    assert not called


def test_vertex_auth_resolution_token_provider_env_apikey_adc_and_missing(monkeypatch):
    import sys
    import types

    from src.agent.search import GeminiAgentSearchClient

    for env in (
        "GOOGLE_CLOUD_ACCESS_TOKEN",
        "VERTEX_AI_SEARCH_ACCESS_TOKEN",
        "VERTEX_AI_SEARCH_API_KEY",
    ):
        monkeypatch.delenv(env, raising=False)

    captured: list = []

    def fake_transport(req, timeout):
        captured.append((req, timeout))
        return json.dumps({"results": []}).encode("utf-8")

    # 1. Injectable token_provider
    c1 = GeminiAgentSearchClient(
        project_id="p",
        data_store_id="ds",
        token_provider=lambda: "injected-tok",
        transport=fake_transport,
    )
    assert c1.search("q1").is_success
    assert captured[-1][0].get_header("Authorization") == "Bearer injected-tok"

    # 2. Env GOOGLE_CLOUD_ACCESS_TOKEN
    monkeypatch.setenv("GOOGLE_CLOUD_ACCESS_TOKEN", "env-gcp-tok")
    c2 = GeminiAgentSearchClient(project_id="p", data_store_id="ds", transport=fake_transport)
    assert c2.search("q2").is_success
    assert captured[-1][0].get_header("Authorization") == "Bearer env-gcp-tok"
    monkeypatch.delenv("GOOGLE_CLOUD_ACCESS_TOKEN")

    # 3. Env VERTEX_AI_SEARCH_API_KEY
    monkeypatch.setenv("VERTEX_AI_SEARCH_API_KEY", "secret-api-key")
    c3 = GeminiAgentSearchClient(project_id="p", data_store_id="ds", transport=fake_transport)
    assert c3.search("q3").is_success
    assert "key=secret-api-key" in captured[-1][0].full_url
    assert captured[-1][0].get_header("Authorization") is None
    monkeypatch.delenv("VERTEX_AI_SEARCH_API_KEY")

    # 4. Optional lazy google.auth ADC
    class FakeCreds:
        valid = False
        token = None

        def refresh(self, _req):
            self.valid = True
            self.token = "adc-refreshed-tok"

    fake_google = types.ModuleType("google")
    fake_auth = types.ModuleType("google.auth")
    fake_auth.default = lambda scopes=None: (FakeCreds(), "p")
    fake_transport_mod = types.ModuleType("google.auth.transport")
    fake_requests_mod = types.ModuleType("google.auth.transport.requests")
    fake_requests_mod.Request = object
    fake_google.auth = fake_auth
    fake_auth.transport = fake_transport_mod
    fake_transport_mod.requests = fake_requests_mod
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.auth", fake_auth)
    monkeypatch.setitem(sys.modules, "google.auth.transport", fake_transport_mod)
    monkeypatch.setitem(sys.modules, "google.auth.transport.requests", fake_requests_mod)

    c4 = GeminiAgentSearchClient(project_id="p", data_store_id="ds", transport=fake_transport)
    assert c4.search("q4").is_success
    assert captured[-1][0].get_header("Authorization") == "Bearer adc-refreshed-tok"

    # 5. Missing credentials returns structured error
    monkeypatch.setattr("src.agent.search._resolve_adc_token", lambda: None)
    c5 = GeminiAgentSearchClient(project_id="p", data_store_id="ds", transport=fake_transport)
    res5 = c5.search("q5")
    assert not res5.is_success
    assert "credentials are not configured" in (res5.error or "")


def test_distill_vertex_search_response_shapes_summary_and_caps():
    from src.agent.search import distill_vertex_search_response

    raw = {
        "results": [
            {
                "document": {
                    "name": "projects/p/documents/1",
                    "derivedStructData": {
                        "title": "<b>Vertex</b> Search Docs",
                        "link": "https://cloud.google.com/search",
                        "snippets": [{"snippet": "Use <b>Discovery Engine</b> &amp; REST."}],
                    },
                }
            },
            {
                "document": {
                    "derivedStructData": {
                        "title": "Extractive Answer Doc",
                        "link": "https://cloud.google.com/answers",
                        "extractive_answers": [{"content": "Extracted answer body."}],
                    }
                }
            },
            {
                "document": {
                    "structData": {
                        "title": "Struct Fallback",
                        "url": "https://example.org/fallback",
                        "description": "Word " * 100,
                    }
                }
            },
        ],
        "summary": {
            "summaryText": "Vertex AI Search supports <b>global</b> &amp; regional endpoints."
        },
    }

    records, summary = distill_vertex_search_response(raw, count=3)
    assert len(records) == 3
    assert records[0] == {
        "title": "Vertex Search Docs",
        "url": "https://cloud.google.com/search",
        "snippet": "Use Discovery Engine & REST.",
    }
    assert records[1]["snippet"] == "Extracted answer body."
    assert len(records[2]["snippet"]) <= MAX_SNIPPET_CHARS
    assert records[2]["snippet"].endswith("...")
    assert summary == "Vertex AI Search supports global & regional endpoints."

    # Count cap enforced
    capped, _ = distill_vertex_search_response(raw, count=1)
    assert len(capped) == 1


def test_vertex_client_errors_timeout_and_caching():
    from src.agent.search import GeminiAgentSearchClient

    # Timeout
    def timeout_transport(_req, _timeout):
        raise TimeoutError("timed out")

    c_to = GeminiAgentSearchClient(
        project_id="p",
        data_store_id="ds",
        access_token="tok",
        timeout_s=2.5,
        transport=timeout_transport,
    )
    res_to = c_to.search("slow")
    assert not res_to.is_success
    assert "timed out after 2.5s" in (res_to.error or "")

    # HTTP 403
    def err_403_transport(_req, _timeout):
        raise urllib.error.HTTPError(
            url="https://discoveryengine.googleapis.com/v1/test",
            code=403,
            msg="Forbidden",
            hdrs={},
            fp=io.BytesIO(b""),
        )

    c_403 = GeminiAgentSearchClient(
        project_id="p",
        data_store_id="ds",
        access_token="tok",
        transport=err_403_transport,
    )
    res_403 = c_403.search("secret")
    assert not res_403.is_success
    assert "403" in (res_403.error or "")

    # Caching + count cap in request body
    calls = 0
    seen_bodies: list[dict] = []

    def ok_transport(req, _timeout):
        nonlocal calls
        calls += 1
        seen_bodies.append(json.loads(req.data.decode("utf-8")))
        return json.dumps({
            "results": [
                {
                    "document": {
                        "derivedStructData": {
                            "title": "Doc 1",
                            "link": "https://example.com/1",
                            "htmlSnippet": "Snippet 1",
                        }
                    }
                }
            ],
            "summary": {"summaryText": "Summary 1"},
        }).encode("utf-8")

    c_ok = GeminiAgentSearchClient(
        project_id="p",
        engine_id="eng",
        access_token="tok",
        transport=ok_transport,
    )
    r1 = c_ok.search("Gorgon Hybrid", count=50)
    assert r1.is_success and not r1.cached
    assert r1.summary == "Summary 1"
    assert seen_bodies[0]["pageSize"] == 10  # clamped to MAX_COUNT
    r2 = c_ok.search("gorgon hybrid", count=50)
    assert r2.is_success and r2.cached and r2.summary == "Summary 1"
    assert calls == 1


def test_create_search_provider_factory(monkeypatch):
    import pytest

    from src.agent.search import GeminiAgentSearchClient, create_search_provider

    monkeypatch.delenv("GORGON_SEARCH_PROVIDER", raising=False)
    assert isinstance(create_search_provider(), BraveSearchClient)
    assert isinstance(create_search_provider("brave"), BraveSearchClient)
    assert isinstance(create_search_provider("gemini_agent"), GeminiAgentSearchClient)
    assert isinstance(create_search_provider("vertex_ai"), GeminiAgentSearchClient)

    monkeypatch.setenv("GORGON_SEARCH_PROVIDER", "gemini_agent")
    assert isinstance(create_search_provider(), GeminiAgentSearchClient)

    monkeypatch.setenv("GORGON_SEARCH_PROVIDER", "vertex_ai")
    assert isinstance(create_search_provider(), GeminiAgentSearchClient)

    with pytest.raises(ValueError, match="Unknown search provider"):
        create_search_provider("unsupported_engine")


def test_vertex_endpoint_url_rejects_ssrf_and_path_injection():
    import pytest

    from src.agent.search import GeminiAgentSearchClient

    called = False

    def fail_transport(_req, _timeout):
        nonlocal called
        called = True
        return b"{}"

    for bad_location in ("evil.com#", "us/../../x", "-us", "us-", "us?x=1", "us west"):
        c = GeminiAgentSearchClient(
            project_id="proj-1",
            location=bad_location,
            data_store_id="ds-1",
            access_token="tok",
            transport=fail_transport,
        )
        with pytest.raises(ValueError, match="location"):
            c.build_endpoint_url()
        res = c.search("hello")
        assert res.is_success is False
        assert res.records == []
        assert "location" in (res.error or "")
        assert not called

    for bad_segment in ("../other", "proj/evil", "id?foo=1", "id#frag", "has space", ".", ".."):
        c_proj = GeminiAgentSearchClient(
            project_id=bad_segment,
            data_store_id="ds-1",
            access_token="tok",
            transport=fail_transport,
        )
        with pytest.raises(ValueError, match="project_id"):
            c_proj.build_endpoint_url()
        res_proj = c_proj.search("hello")
        assert res_proj.is_success is False
        assert res_proj.records == []
        assert not called

        c_ds = GeminiAgentSearchClient(
            project_id="proj-1",
            data_store_id=bad_segment,
            access_token="tok",
            transport=fail_transport,
        )
        with pytest.raises(ValueError, match="data_store_id"):
            c_ds.build_endpoint_url()
        res_ds = c_ds.search("hello")
        assert res_ds.is_success is False
        assert res_ds.records == []
        assert not called


def test_vertex_token_provider_exception_and_secret_redaction():
    from src.agent.search import GeminiAgentSearchClient

    secret_key = "AIzaSySuperSecretKey12345"

    # 1. token_provider raises an exception containing sensitive token/key text
    def failing_provider():
        raise RuntimeError(f"ADC refresh failed for https://auth.example?key={secret_key}")

    c_tok_err = GeminiAgentSearchClient(
        project_id="proj-1",
        data_store_id="ds-1",
        token_provider=failing_provider,
    )
    res_tok_err = c_tok_err.search("query")
    assert res_tok_err.is_success is False
    assert res_tok_err.records == []
    assert "[REDACTED]" in (res_tok_err.error or "")
    assert secret_key not in (res_tok_err.error or "")

    # 2. URLError containing API key in error string is redacted
    def url_err_transport(_req, _timeout):
        raise urllib.error.URLError(
            f"Connection failed to https://discoveryengine.googleapis.com/v1/x:search?key={secret_key}"
        )

    c_url_err = GeminiAgentSearchClient(
        project_id="proj-1",
        data_store_id="ds-1",
        api_key=secret_key,
        transport=url_err_transport,
    )
    res_url_err = c_url_err.search("query")
    assert res_url_err.is_success is False
    assert "[REDACTED]" in (res_url_err.error or "")
    assert secret_key not in (res_url_err.error or "")

    # 3. HTTPError (500) whose reason echoes the API key is redacted
    def http_err_transport(_req, _timeout):
        raise urllib.error.HTTPError(
            url=f"https://discoveryengine.googleapis.com/v1/x:search?key={secret_key}",
            code=500,
            msg=f"Upstream failure for key={secret_key}",
            hdrs={},
            fp=io.BytesIO(b""),
        )

    c_http_err = GeminiAgentSearchClient(
        project_id="proj-1",
        data_store_id="ds-1",
        api_key=secret_key,
        transport=http_err_transport,
    )
    res_http_err = c_http_err.search("query")
    assert res_http_err.is_success is False
    assert "[REDACTED]" in (res_http_err.error or "")
    assert secret_key not in (res_http_err.error or "")


def test_distill_vertex_search_response_non_string_fields():
    from src.agent.search import distill_vertex_search_response

    raw = {
        "results": [
            {
                "document": {
                    "derivedStructData": {
                        "title": 404,
                        "link": "https://example.com/non-str",
                        "snippets": [{"snippet": ["part1", "part2"]}],
                    }
                }
            },
            {
                "document": {
                    "structData": {
                        "title": ["Structured", "Title"],
                        "url": "https://example.com/struct",
                        "description": 12345,
                    }
                }
            },
        ],
        "summary": {"summaryText": 999},
    }

    records, summary = distill_vertex_search_response(raw, count=5)
    assert len(records) == 2
    assert records[0]["title"] == "404"
    assert records[0]["snippet"] == "['part1', 'part2']"
    assert records[1]["title"] == "['Structured', 'Title']"
    assert records[1]["snippet"] == "12345"
    assert summary == "999"



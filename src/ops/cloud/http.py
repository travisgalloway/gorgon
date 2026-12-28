"""Stdlib JSON HTTP transport helper with secret redaction for cloud providers (#614).

ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Optional, Sequence


_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-~+/=]+", re.IGNORECASE)
_QUERY_KEY_RE = re.compile(r"([?&](?:api_key|key|token)=)[^&\s]+", re.IGNORECASE)
_HEADER_KEY_RE = re.compile(r"(X-API-KEY\s*[:=]\s*)[A-Za-z0-9._\-~+/=]+", re.IGNORECASE)


def redact_secrets(text: str, secrets: Sequence[str] = ()) -> str:
    """Redact explicit secret values and common auth token patterns from error strings."""
    out = str(text)
    for secret in secrets:
        if secret and len(secret) >= 4:
            out = out.replace(secret, "[REDACTED]")
            encoded = urllib.parse.quote(secret, safe="")
            if encoded != secret:
                out = out.replace(encoded, "[REDACTED]")
    out = _BEARER_RE.sub(r"\1[REDACTED]", out)
    out = _QUERY_KEY_RE.sub(r"\1[REDACTED]", out)
    out = _HEADER_KEY_RE.sub(r"\1[REDACTED]", out)
    return out


class CloudHTTPError(RuntimeError):
    """Structured HTTP or transport error raised by cloud provider adapters."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "cloud",
        method: str = "GET",
        url: str = "",
        status_code: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.method = method
        self.url = url
        self.status_code = status_code


def request_json(
    url: str,
    *,
    method: str = "GET",
    headers: Optional[dict[str, str]] = None,
    params: Optional[dict[str, Any]] = None,
    body: Any = None,
    timeout: float = 30.0,
    allow_404: bool = False,
    provider: str = "cloud",
    secrets_to_redact: Sequence[str] = (),
    opener: Optional[Callable[..., Any]] = None,
) -> Any:
    """Execute an HTTP JSON request using Python stdlib `urllib.request`.

    - Appends `params` as query parameters when provided.
    - Encodes `body` as UTF-8 JSON when provided.
    - Returns `None` on HTTP 404 when `allow_404=True`.
    - Redacts secrets from all raised `CloudHTTPError` messages.
    """
    full_url = url
    if params:
        encoded = urllib.parse.urlencode(
            [(k, v) for k, v in params.items() if v is not None],
            doseq=True,
        )
        if encoded:
            sep = "&" if "?" in full_url else "?"
            full_url = f"{full_url}{sep}{encoded}"

    req_headers: dict[str, str] = {
        "Accept": "application/json",
        "User-Agent": "gorgon-cloud-ops/1.0",
    }
    if headers:
        req_headers.update(headers)

    data: Optional[bytes] = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")

    req = urllib.request.Request(full_url, data=data, headers=req_headers, method=method.upper())
    do_open = opener or urllib.request.urlopen
    safe_url = redact_secrets(full_url, secrets_to_redact)

    try:
        with do_open(req, timeout=timeout) as resp:
            raw = resp.read()
            if not raw:
                return {}
            text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
            if not text.strip():
                return {}
            return json.loads(text)
    except urllib.error.HTTPError as exc:
        if exc.code == 404 and allow_404:
            return None
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            err_body = ""
        safe_body = redact_secrets(err_body[:400], secrets_to_redact)
        raise CloudHTTPError(
            f"{provider} HTTP {exc.code} on {method.upper()} {safe_url}: {safe_body}",
            provider=provider,
            method=method.upper(),
            url=safe_url,
            status_code=exc.code,
        ) from exc
    except urllib.error.URLError as exc:
        safe_reason = redact_secrets(str(exc.reason), secrets_to_redact)
        raise CloudHTTPError(
            f"{provider} transport error on {method.upper()} {safe_url}: {safe_reason}",
            provider=provider,
            method=method.upper(),
            url=safe_url,
        ) from exc
    except (TimeoutError, OSError) as exc:
        safe_reason = redact_secrets(str(exc), secrets_to_redact)
        raise CloudHTTPError(
            f"{provider} transport error on {method.upper()} {safe_url}: {safe_reason}",
            provider=provider,
            method=method.upper(),
            url=safe_url,
        ) from exc
    except json.JSONDecodeError as exc:
        safe_reason = redact_secrets(str(exc), secrets_to_redact)
        raise CloudHTTPError(
            f"{provider} invalid JSON response on {method.upper()} {safe_url}: {safe_reason}",
            provider=provider,
            method=method.upper(),
            url=safe_url,
        ) from exc

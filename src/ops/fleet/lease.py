"""Single-writer R2 fencing lease above the hardware seam (#621).

Coordinates exclusive checkpoint-publication ownership over a remote R2 / fsspec
checkpoint prefix using `<ckpt_uri>/lease.json` (`owner_id`, `host_id`,
`expires_at`, monotonic `fencing_token`).

ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import time
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from src.data.r2_sync import (
    _is_s3_uri,
    r2_boto3_client,
    read_json_if_exists,
    upload_json_atomic,
)

LEASE_VERSION = 1
DEFAULT_LEASE_FILENAME = "lease.json"
DEFAULT_LEASE_TTL_SECONDS = 600.0


class LeaseConflictError(RuntimeError):
    """Raised when another active owner holds an unexpired fencing lease."""


class FencingTokenError(RuntimeError):
    """Raised when a writer's fencing token is missing, stale, mismatched, or expired."""


@dataclass(frozen=True)
class LeaseRecord:
    """Immutable snapshot of `<ckpt_uri>/lease.json`."""

    owner_id: str
    host_id: str
    fencing_token: int
    acquired_at: float
    renewed_at: float
    expires_at: float
    ttl_seconds: float
    version: int = LEASE_VERSION

    def is_expired(self, now: float) -> bool:
        """Return True when `now` is at or past `expires_at`."""
        return float(now) >= float(self.expires_at)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": int(self.version),
            "owner_id": str(self.owner_id),
            "host_id": str(self.host_id),
            "fencing_token": int(self.fencing_token),
            "acquired_at": float(self.acquired_at),
            "renewed_at": float(self.renewed_at),
            "expires_at": float(self.expires_at),
            "ttl_seconds": float(self.ttl_seconds),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LeaseRecord":
        if not isinstance(data, dict):
            raise ValueError(f"lease record must be a JSON object, got {type(data).__name__}")
        version = data.get("version", LEASE_VERSION)
        if isinstance(version, bool) or not isinstance(version, int) or version != LEASE_VERSION:
            raise ValueError(f"unsupported lease version {version!r} (expected {LEASE_VERSION})")
        owner_id = data.get("owner_id")
        host_id = data.get("host_id")
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError(f"invalid lease owner_id: {owner_id!r}")
        if not isinstance(host_id, str) or not host_id.strip():
            raise ValueError(f"invalid lease host_id: {host_id!r}")
        token = data.get("fencing_token")
        if isinstance(token, bool) or not isinstance(token, int) or token < 1:
            raise ValueError(f"invalid lease fencing_token: {token!r}")

        def _req_float(key: str) -> float:
            raw = data.get(key)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                raise ValueError(f"invalid lease {key}: {raw!r}")
            return float(raw)

        return cls(
            version=version,
            owner_id=owner_id,
            host_id=host_id,
            fencing_token=token,
            acquired_at=_req_float("acquired_at"),
            renewed_at=_req_float("renewed_at"),
            expires_at=_req_float("expires_at"),
            ttl_seconds=_req_float("ttl_seconds"),
        )


def _split_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"expected s3://bucket/key URI, got {uri!r}")
    return parsed.netloc, parsed.path.lstrip("/")


def _is_s3_not_found(exc: BaseException) -> bool:
    resp = getattr(exc, "response", None)
    if isinstance(resp, dict):
        code = str((resp.get("Error") or {}).get("Code") or "")
        status = (resp.get("ResponseMetadata") or {}).get("HTTPStatusCode")
        if code in ("NoSuchKey", "404", "NotFound") or status == 404:
            return True
    return isinstance(exc, FileNotFoundError)


def _is_s3_precondition_failed(exc: BaseException) -> bool:
    resp = getattr(exc, "response", None)
    if isinstance(resp, dict):
        code = str((resp.get("Error") or {}).get("Code") or "")
        status = (resp.get("ResponseMetadata") or {}).get("HTTPStatusCode")
        if code in ("PreconditionFailed", "ConditionalRequestConflict", "412") or status in (409, 412):
            return True
    return False


class R2FencingLease:
    """Single-writer fencing lease backed by `<ckpt_uri>/lease.json`.

    Uses S3 conditional `PutObject` (`If-None-Match` / `If-Match`) when targeting
    `s3://` URIs and falls back to `fsspec` atomic JSON write + read-back verification
    for local / `file://` / `memory://` URIs.
    """

    def __init__(
        self,
        ckpt_uri: str,
        *,
        lease_filename: str = DEFAULT_LEASE_FILENAME,
        clock: Callable[[], float] = time.time,
        boto3_client: Any = None,
    ) -> None:
        if not isinstance(ckpt_uri, str) or not ckpt_uri.strip():
            raise ValueError("ckpt_uri must be a non-empty URI")
        if not isinstance(lease_filename, str) or not lease_filename.strip() or "/" in lease_filename:
            raise ValueError(f"invalid lease_filename: {lease_filename!r}")
        self.ckpt_uri = ckpt_uri.rstrip("/")
        self.lease_filename = lease_filename
        self.lease_uri = f"{self.ckpt_uri}/{self.lease_filename}"
        self._clock = clock
        self._boto3_client = boto3_client

    def _s3_client(self):
        if self._boto3_client is not None:
            return self._boto3_client
        if not _is_s3_uri(self.lease_uri):
            return None
        try:
            self._boto3_client = r2_boto3_client()
            return self._boto3_client
        except ImportError:
            return None

    def _read_with_etag(self) -> tuple[Optional[LeaseRecord], Optional[str]]:
        client = self._s3_client()
        if client is not None:
            bucket, key = _split_s3_uri(self.lease_uri)
            try:
                resp = client.get_object(Bucket=bucket, Key=key)
            except Exception as exc:  # noqa: BLE001
                if _is_s3_not_found(exc):
                    return None, None
                raise
            raw_bytes = resp["Body"].read()
            payload = json.loads(raw_bytes.decode("utf-8"))
            etag = resp.get("ETag")
            return LeaseRecord.from_dict(payload), str(etag) if etag is not None else None

        data = read_json_if_exists(self.lease_uri)
        if data is None:
            return None, None
        return LeaseRecord.from_dict(data), None

    def _write_conditional(
        self,
        record: LeaseRecord,
        *,
        expected_etag: Optional[str],
        conflict_exc_cls: type[Exception],
        context: str,
    ) -> None:
        client = self._s3_client()
        if client is not None:
            bucket, key = _split_s3_uri(self.lease_uri)
            body = json.dumps(record.to_dict(), indent=2).encode("utf-8")
            put_kw: dict[str, Any] = {
                "Bucket": bucket,
                "Key": key,
                "Body": body,
                "ContentType": "application/json",
            }
            if expected_etag is None:
                put_kw["IfNoneMatch"] = "*"
            else:
                put_kw["IfMatch"] = expected_etag
            try:
                client.put_object(**put_kw)
            except Exception as exc:  # noqa: BLE001
                if _is_s3_precondition_failed(exc):
                    raise conflict_exc_cls(
                        f"Conditional lease write failed during {context} at {self.lease_uri}: {exc}"
                    ) from exc
                raise
            return

        upload_json_atomic(record.to_dict(), self.lease_uri)
        verify_rec, _ = self._read_with_etag()
        if (
            verify_rec is None
            or verify_rec.owner_id != record.owner_id
            or verify_rec.fencing_token != record.fencing_token
        ):
            raise conflict_exc_cls(
                f"Concurrent lease modification detected during {context} at {self.lease_uri}"
            )

    def read(self) -> Optional[LeaseRecord]:
        """Read the current remote `lease.json`, or return `None` if absent."""
        record, _ = self._read_with_etag()
        return record

    def acquire(
        self,
        owner_id: str,
        host_id: str,
        *,
        ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
        now: Optional[float] = None,
    ) -> LeaseRecord:
        """Acquire exclusive single-writer ownership with a strictly higher `fencing_token`."""
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("owner_id must be a non-empty string")
        if not isinstance(host_id, str) or not host_id.strip():
            raise ValueError("host_id must be a non-empty string")
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, (int, float))
            or not math.isfinite(float(ttl_seconds))
            or float(ttl_seconds) <= 0.0
        ):
            raise ValueError(f"ttl_seconds must be finite and > 0, got {ttl_seconds!r}")

        ts = float(self._clock() if now is None else now)
        current, etag = self._read_with_etag()
        if current is not None and not current.is_expired(ts) and current.owner_id != owner_id:
            remaining = current.expires_at - ts
            raise LeaseConflictError(
                f"Active lease at {self.lease_uri} is held by owner_id={current.owner_id!r} "
                f"(host={current.host_id!r}, fencing_token={current.fencing_token}, "
                f"expires_in={remaining:.1f}s)"
            )

        next_token = (current.fencing_token + 1) if current is not None else 1
        record = LeaseRecord(
            version=LEASE_VERSION,
            owner_id=owner_id,
            host_id=host_id,
            fencing_token=next_token,
            acquired_at=ts,
            renewed_at=ts,
            expires_at=ts + float(ttl_seconds),
            ttl_seconds=float(ttl_seconds),
        )
        self._write_conditional(
            record,
            expected_etag=etag,
            conflict_exc_cls=LeaseConflictError,
            context="acquire",
        )
        return record

    def renew(
        self,
        lease: LeaseRecord,
        *,
        ttl_seconds: Optional[float] = None,
        now: Optional[float] = None,
    ) -> LeaseRecord:
        """Extend `expires_at` for an active lease without changing `fencing_token`."""
        ttl = lease.ttl_seconds if ttl_seconds is None else ttl_seconds
        if (
            isinstance(ttl, bool)
            or not isinstance(ttl, (int, float))
            or not math.isfinite(float(ttl))
            or float(ttl) <= 0.0
        ):
            raise ValueError(f"ttl_seconds must be finite and > 0, got {ttl!r}")

        ts = float(self._clock() if now is None else now)
        current, etag = self._read_with_etag()
        if current is None:
            raise FencingTokenError(
                f"Cannot renew missing lease at {self.lease_uri} "
                f"(expected owner_id={lease.owner_id!r}, fencing_token={lease.fencing_token})"
            )
        if current.owner_id != lease.owner_id or current.fencing_token != lease.fencing_token:
            raise FencingTokenError(
                f"Lease superseded at {self.lease_uri}: expected "
                f"(owner_id={lease.owner_id!r}, token={lease.fencing_token}), found "
                f"(owner_id={current.owner_id!r}, token={current.fencing_token})"
            )
        if current.is_expired(ts):
            raise FencingTokenError(
                f"Lease expired at {self.lease_uri} for owner_id={lease.owner_id!r} "
                f"(token={lease.fencing_token}, expired_at={current.expires_at})"
            )

        updated = LeaseRecord(
            version=LEASE_VERSION,
            owner_id=current.owner_id,
            host_id=current.host_id,
            fencing_token=current.fencing_token,
            acquired_at=current.acquired_at,
            renewed_at=ts,
            expires_at=ts + float(ttl),
            ttl_seconds=float(ttl),
        )
        self._write_conditional(
            updated,
            expected_etag=etag,
            conflict_exc_cls=FencingTokenError,
            context="renew",
        )
        return updated

    def verify(
        self,
        owner_id: str,
        fencing_token: int,
        *,
        now: Optional[float] = None,
    ) -> LeaseRecord:
        """Verify remote `lease.json` matches `(owner_id, fencing_token)` and is unexpired."""
        ts = float(self._clock() if now is None else now)
        current, _ = self._read_with_etag()
        if current is None:
            raise FencingTokenError(
                f"Missing remote lease at {self.lease_uri}; refusing to publish with "
                f"owner_id={owner_id!r}, fencing_token={fencing_token}"
            )
        if current.fencing_token != fencing_token or current.owner_id != owner_id:
            raise FencingTokenError(
                f"Stale fencing token at {self.lease_uri}: caller has "
                f"(owner_id={owner_id!r}, token={fencing_token}) but active lease is "
                f"(owner_id={current.owner_id!r}, token={current.fencing_token}, "
                f"host={current.host_id!r})"
            )
        if current.is_expired(ts):
            raise FencingTokenError(
                f"Expired fencing lease at {self.lease_uri}: owner_id={owner_id!r}, "
                f"token={fencing_token}, expires_at={current.expires_at} <= now={ts}"
            )
        return current

    def release(
        self,
        owner_id: str,
        fencing_token: int,
        *,
        now: Optional[float] = None,
    ) -> bool:
        """Release the lease by setting `expires_at = 0.0` while preserving `fencing_token`."""
        ts = float(self._clock() if now is None else now)
        current, etag = self._read_with_etag()
        if current is None or current.owner_id != owner_id or current.fencing_token != fencing_token:
            return False

        released = LeaseRecord(
            version=LEASE_VERSION,
            owner_id=current.owner_id,
            host_id=current.host_id,
            fencing_token=current.fencing_token,
            acquired_at=current.acquired_at,
            renewed_at=ts,
            expires_at=0.0,
            ttl_seconds=current.ttl_seconds,
        )
        try:
            self._write_conditional(
                released,
                expected_etag=etag,
                conflict_exc_cls=FencingTokenError,
                context="release",
            )
        except FencingTokenError:
            return False
        return True

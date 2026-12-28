"""Tests for the single-writer R2 fencing lease above the hardware seam (#621)."""

from __future__ import annotations

import io
import uuid

import pytest

from src.ops.fleet import (
    FencingTokenError,
    LeaseConflictError,
    LeaseRecord,
    R2FencingLease,
)


class _FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = float(t)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += float(dt)
        return self.t


class _FakeS3Error(Exception):
    def __init__(self, code: str, status: int) -> None:
        super().__init__(f"{code} ({status})")
        self.response = {
            "Error": {"Code": code},
            "ResponseMetadata": {"HTTPStatusCode": status},
        }


class _FakeConditionalS3Client:
    """In-memory S3 client enforcing `IfNoneMatch` and `IfMatch` preconditions."""

    def __init__(self) -> None:
        self._objects: dict[tuple[str, str], tuple[bytes, str]] = {}
        self._seq = 0

    def get_object(self, *, Bucket: str, Key: str) -> dict:
        entry = self._objects.get((Bucket, Key))
        if entry is None:
            raise _FakeS3Error("NoSuchKey", 404)
        body, etag = entry
        return {"Body": io.BytesIO(body), "ETag": etag}

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str = "application/json",
        IfNoneMatch: str | None = None,
        IfMatch: str | None = None,
    ) -> dict:
        existing = self._objects.get((Bucket, Key))
        if IfNoneMatch == "*" and existing is not None:
            raise _FakeS3Error("PreconditionFailed", 412)
        if IfMatch is not None:
            if existing is None or existing[1] != IfMatch:
                raise _FakeS3Error("PreconditionFailed", 412)
        self._seq += 1
        etag = f'"etag-{self._seq}"'
        self._objects[(Bucket, Key)] = (bytes(Body), etag)
        return {"ETag": etag}


def _mem_uri() -> str:
    return f"memory://gorgon-lease-test-{uuid.uuid4().hex}/ckpt"


def test_first_acquire_sets_fencing_token_one():
    clock = _FakeClock(1000.0)
    mgr = R2FencingLease(_mem_uri(), clock=clock)

    assert mgr.read() is None
    rec = mgr.acquire("owner-a", "host-a", ttl_seconds=60.0)

    assert isinstance(rec, LeaseRecord)
    assert rec.owner_id == "owner-a"
    assert rec.host_id == "host-a"
    assert rec.fencing_token == 1
    assert rec.acquired_at == 1000.0
    assert rec.renewed_at == 1000.0
    assert rec.expires_at == 1060.0
    assert mgr.read() == rec


def test_active_lease_blocks_competing_writer():
    clock = _FakeClock(1000.0)
    uri = _mem_uri()
    mgr_a = R2FencingLease(uri, clock=clock)
    mgr_b = R2FencingLease(uri, clock=clock)

    rec_a = mgr_a.acquire("owner-a", "host-a", ttl_seconds=120.0)
    clock.advance(30.0)

    with pytest.raises(LeaseConflictError, match="owner-a"):
        mgr_b.acquire("owner-b", "host-b", ttl_seconds=120.0)

    assert mgr_a.read() == rec_a


def test_expired_lease_takeover_increments_fencing_token():
    clock = _FakeClock(1000.0)
    uri = _mem_uri()
    mgr = R2FencingLease(uri, clock=clock)

    rec_a = mgr.acquire("owner-a", "host-a", ttl_seconds=60.0)
    assert rec_a.fencing_token == 1

    clock.advance(60.0)  # now == expires_at -> expired
    rec_b = mgr.acquire("owner-b", "host-b", ttl_seconds=90.0)

    assert rec_b.owner_id == "owner-b"
    assert rec_b.host_id == "host-b"
    assert rec_b.fencing_token == 2
    assert rec_b.expires_at == 1150.0


def test_renew_extends_expiry_without_changing_fencing_token():
    clock = _FakeClock(2000.0)
    mgr = R2FencingLease(_mem_uri(), clock=clock)

    rec = mgr.acquire("owner-a", "host-a", ttl_seconds=60.0)
    clock.advance(40.0)
    renewed = mgr.renew(rec, ttl_seconds=100.0)

    assert renewed.fencing_token == rec.fencing_token == 1
    assert renewed.acquired_at == 2000.0
    assert renewed.renewed_at == 2040.0
    assert renewed.expires_at == 2140.0

    # Expired lease cannot be renewed.
    clock.advance(101.0)
    with pytest.raises(FencingTokenError, match="expired|Expired"):
        mgr.renew(renewed)


def test_release_preserves_fencing_token_monotonicity():
    clock = _FakeClock(3000.0)
    mgr = R2FencingLease(_mem_uri(), clock=clock)

    rec_a = mgr.acquire("owner-a", "host-a", ttl_seconds=300.0)
    assert rec_a.fencing_token == 1

    # Wrong owner cannot release.
    assert mgr.release("owner-b", 1) is False
    assert mgr.verify("owner-a", 1).fencing_token == 1

    # Clean release marks expires_at=0.0 while keeping fencing_token=1 on disk.
    assert mgr.release("owner-a", 1) is True
    released = mgr.read()
    assert released is not None
    assert released.fencing_token == 1
    assert released.expires_at == 0.0

    # Immediate re-acquire by another host increments to fencing_token=2.
    rec_b = mgr.acquire("owner-b", "host-b", ttl_seconds=300.0)
    assert rec_b.fencing_token == 2


def test_verify_rejects_stale_fencing_token_and_missing_lease():
    clock = _FakeClock(4000.0)
    mgr = R2FencingLease(_mem_uri(), clock=clock)

    with pytest.raises(FencingTokenError, match="Missing"):
        mgr.verify("owner-a", 1)

    rec_a = mgr.acquire("owner-a", "host-a", ttl_seconds=50.0)
    assert mgr.verify("owner-a", rec_a.fencing_token) == rec_a

    # Host A partitions until expiry; host B takes over with token=2.
    clock.advance(60.0)
    rec_b = mgr.acquire("owner-b", "host-b", ttl_seconds=300.0)
    assert rec_b.fencing_token == 2

    # Zombie host A is rejected on both verify() and renew().
    with pytest.raises(FencingTokenError, match="Stale"):
        mgr.verify("owner-a", rec_a.fencing_token)
    with pytest.raises(FencingTokenError, match="superseded"):
        mgr.renew(rec_a)

    # Host B passes verify().
    assert mgr.verify("owner-b", rec_b.fencing_token) == rec_b


def test_s3_conditional_put_enforces_preconditions():
    clock = _FakeClock(5000.0)
    fake_s3 = _FakeConditionalS3Client()
    uri = "s3://gorgon-test-bucket/ckpt/run1"
    mgr = R2FencingLease(uri, clock=clock, boto3_client=fake_s3)

    rec_a = mgr.acquire("owner-a", "host-a", ttl_seconds=60.0)
    assert rec_a.fencing_token == 1

    # Simulate a racing conditional write by directly mutating the underlying object
    # after reading ETag -> _write_conditional with stale ETag raises LeaseConflictError.
    _, stale_etag = mgr._read_with_etag()
    mgr.renew(rec_a, ttl_seconds=120.0)  # bumps ETag in fake_s3
    with pytest.raises(LeaseConflictError, match="Conditional"):
        mgr._write_conditional(
            rec_a,
            expected_etag=stale_etag,
            conflict_exc_cls=LeaseConflictError,
            context="race-test",
        )

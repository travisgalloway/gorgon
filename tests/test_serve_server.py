"""Tests for the stateful HTTP/SSE model server seam (`src/serve/server.py`, #465).

Covers:
  * StatefulModelService unit behavior, validation, LRU eviction, and thread safety
  * HTTP/SSE transport, 5-endpoint contract, error envelopes, client disconnect, Unix socket
  * CLI argument parsing and validation
  * Portable E2E HTTP/SSE streaming & turn-boundary snapshot/rewind parity against
    `SessionStore`, `SessionHistory`, `RewindTree`, and `generate()`
  * Backend-gated parity over real `MLXMambaModel` (when `mlx` is installed) and
    `CUDAMambaModel` (when `torch` is installed)
"""

from __future__ import annotations

import http.client
import json
import socket
import stat
import tempfile
import threading
import urllib.error
import urllib.request
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.data.tokenize import ByteTokenizer
from src.model.blocks import MambaConfig
from src.serve import sampling
from src.serve.generate import generate
from src.serve.server import (
    ServerError,
    StatefulModelService,
    StreamRequest,
    build_arg_parser,
    create_server,
    main,
)
from src.serve.sessions import (
    SessionHistory,
    SessionStore,
    kv_cache_memory_bytes,
    per_session_state_bytes,
)


class StatefulFakeModel:
    """Deterministic portable ModelInterface stand-in with state-dependent logits.

    State tracks `[running_sum, step_count]`, and logits depend non-trivially on both the
    accumulated state and current token so any missed token, wrong prefill/step path, or
    corrupted rewind snapshot immediately diverges.
    """

    def __init__(self, vocab_size: int = 16, seq_len: int = 128, config: Any = None) -> None:
        self.config = config if config is not None else SimpleNamespace(
            n_layers=2,
            d_conv=4,
            d_inner=64,
            n_heads=4,
            head_dim=16,
            d_state=8,
            precision="fp32",
            vocab_size=vocab_size,
            seq_len=seq_len,
        )
        self.prefill_calls = 0
        self.prefill_with_state_calls = 0
        self.step_calls = 0
        self.worker_thread_ids: set[int] = set()

    def init_state(self, batch_size: int) -> np.ndarray:
        self.worker_thread_ids.add(threading.get_ident())
        return np.zeros((batch_size, 2), dtype=np.int64)

    def _logits_from_state(self, state: np.ndarray, token: np.ndarray) -> np.ndarray:
        vocab = self.config.vocab_size
        batch = state.shape[0]
        logits = np.zeros((batch, vocab), dtype=np.float32)
        for b in range(batch):
            running_sum = int(state[b, 0])
            count = int(state[b, 1])
            tok = int(token[b])
            idx = np.arange(vocab, dtype=np.float32)
            # Smooth, state-dependent scores with a clear unique peak.
            peak = (running_sum * 3 + count * 5 + tok * 7 + 1) % vocab
            logits[b] = np.sin(idx + running_sum * 0.37 + count * 0.19) * 0.5
            logits[b, peak] += 4.0
        return logits

    def step(self, token: Any, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.worker_thread_ids.add(threading.get_ident())
        self.step_calls += 1
        tok_arr = np.asarray(token, dtype=np.int64).reshape(-1)
        new_state = state.copy()
        new_state[:, 0] += tok_arr
        new_state[:, 1] += 1
        logits = self._logits_from_state(new_state, tok_arr)
        return logits, new_state

    def prefill(
        self,
        token_batch: Any,
        seg_ids: Any = None,
        *,
        last_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert seg_ids is None
        self.worker_thread_ids.add(threading.get_ident())
        self.prefill_calls += 1
        tokens = np.asarray(token_batch, dtype=np.int64)
        state = self.init_state(tokens.shape[0])
        rows = []
        for t in range(tokens.shape[1]):
            tok_col = tokens[:, t]
            state = state.copy()
            state[:, 0] += tok_col
            state[:, 1] += 1
            rows.append(self._logits_from_state(state, tok_col))
        return (rows[-1] if last_only else np.stack(rows, axis=1)), state

    def prefill_with_state(
        self,
        token_batch: Any,
        state: np.ndarray,
        *,
        last_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.worker_thread_ids.add(threading.get_ident())
        self.prefill_with_state_calls += 1
        tokens = np.asarray(token_batch, dtype=np.int64)
        cur = self.clone_state(state)
        rows = []
        for t in range(tokens.shape[1]):
            tok_col = tokens[:, t]
            cur = cur.copy()
            cur[:, 0] += tok_col
            cur[:, 1] += 1
            rows.append(self._logits_from_state(cur, tok_col))
        return (rows[-1] if last_only else np.stack(rows, axis=1)), cur

    def clone_state(self, state: np.ndarray) -> np.ndarray:
        return np.array(state, copy=True)


class LegacyStatefulFakeModel:
    """Legacy portable ModelInterface stand-in WITHOUT `prefill_with_state`."""

    def __init__(self, vocab_size: int = 16, seq_len: int = 128) -> None:
        self._inner = StatefulFakeModel(vocab_size=vocab_size, seq_len=seq_len)
        self.config = self._inner.config

    def init_state(self, batch_size: int) -> np.ndarray:
        return self._inner.init_state(batch_size)

    def step(self, token: Any, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._inner.step(token, state)

    def prefill(
        self,
        token_batch: Any,
        seg_ids: Any = None,
        *,
        last_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._inner.prefill(token_batch, seg_ids, last_only=last_only)

    def clone_state(self, state: np.ndarray) -> np.ndarray:
        return self._inner.clone_state(state)


# --- HTTP / SSE test helpers --------------------------------------------------------


class _RunningServer:
    """Context manager running `StatefulModelHTTPServer` on an ephemeral localhost port."""

    def __init__(self, service: StatefulModelService) -> None:
        self.service = service
        self.server = create_server(service, host="127.0.0.1", port=0)
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return self.server.base_url

    @property
    def port(self) -> int:
        return self.server.port

    def __enter__(self) -> _RunningServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5.0)
        self.service.close()


def _json_request(
    base_url: str,
    method: str,
    path: str,
    body: dict[str, Any] | bytes | None = None,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    data: bytes | None
    headers: dict[str, str] = {}
    if isinstance(body, bytes):
        data = body
        headers["Content-Type"] = "application/json"
    elif body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    else:
        data = None

    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, dict(resp.headers.items()), json.loads(raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return exc.code, dict(exc.headers.items()), json.loads(raw)


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:"):].strip())
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _sse_request(
    base_url: str,
    path: str,
    body: dict[str, Any],
) -> tuple[int, dict[str, str], list[tuple[str, dict[str, Any]]]]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, dict(resp.headers.items()), _parse_sse(raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return exc.code, dict(exc.headers.items()), [("http_error", json.loads(raw))]


# --- 1. Service unit tests ----------------------------------------------------------


def test_service_model_info_rewind_enabled_and_disabled():
    model = StatefulFakeModel(vocab_size=32, seq_len=256)
    with StatefulModelService(
        model,
        backend_name="mlx",
        max_concurrent=4,
        default_rewind_depth=16,
    ) as svc:
        info = svc.model_info()
        assert info == {
            "vocab_size": 32,
            "max_ctx": 256,
            "supports_rewind": True,
            "backend": "mlx",
            "per_session_state_bytes": per_session_state_bytes(model.config),
            "kv_cache_bytes_per_token": 0,
            "active_memory_bytes": 0,
            "memory_budget_bytes": None,
            "token_quantum": 6,
            "max_concurrent": 4,
            "active_sessions": 0,
            "lsp_masking": False,
        }

    with StatefulModelService(model, default_rewind_depth=0) as svc_no_rewind:
        assert svc_no_rewind.model_info()["supports_rewind"] is False


def test_service_session_lifecycle_and_lru_eviction():
    with StatefulModelService(StatefulFakeModel(), max_concurrent=2) as svc:
        s1 = svc.create_session(session_id="s1")
        s2 = svc.create_session(session_id="s2")
        assert s1["evicted_session_ids"] == []
        assert s2["evicted_session_ids"] == []
        assert svc.model_info()["active_sessions"] == 2

        # Duplicate session_id -> 409
        with pytest.raises(ServerError) as dup:
            svc.create_session(session_id="s1")
        assert dup.value.status == 409
        assert dup.value.code == "session_already_exists"

        # Creating a 3rd session evicts LRU "s1"
        s3 = svc.create_session(session_id="s3")
        assert s3["evicted_session_ids"] == ["s1"]
        assert svc.model_info()["active_sessions"] == 2

        # Evicted session is gone
        with pytest.raises(ServerError) as missing:
            svc.delete_session("s1")
        assert missing.value.status == 404
        assert missing.value.code == "session_not_found"

        # Explicit delete removes s2
        deleted = svc.delete_session("s2")
        assert deleted == {"session_id": "s2", "deleted": True}
        assert svc.model_info()["active_sessions"] == 1


def test_service_validation_rejects_bad_inputs():
    with StatefulModelService(StatefulFakeModel(vocab_size=8)) as svc:
        svc.create_session(session_id="s1")

        for bad_sid in ("", "   ", "a/b"):
            with pytest.raises(ServerError) as exc:
                svc.create_session(session_id=bad_sid)
            assert exc.value.status == 400

        with pytest.raises(ServerError) as exc:
            svc.create_session(session_id="bad_depth", rewind_depth=-1)
        assert exc.value.status == 400

        bad_payloads = [
            {},
            {"token_ids": []},
            {"token_ids": [1], "prompt": "hi"},
            {"prompt": "hi"},  # no tokenizer attached
            {"token_ids": [8]},  # out of vocab
            {"token_ids": [-1]},
            {"token_ids": [True]},
            {"token_ids": [1], "max_new_tokens": -1},
            {"token_ids": [1], "temperature": -0.1},
            {"token_ids": [1], "temperature": float("nan")},
            {"token_ids": [1], "repetition_penalty": 0.9},
            {"token_ids": [1], "top_k": 0},
            {"token_ids": [1], "top_p": 0.0},
            {"token_ids": [1], "top_p": 1.5},
            {"token_ids": [1], "no_repeat_ngram_size": 0},
            {"token_ids": [1], "eos_ids": [99]},
        ]
        for payload in bad_payloads:
            with pytest.raises(ServerError) as exc:
                svc.validate_stream_request("s1", payload)
            assert exc.value.status == 400, f"expected 400 for {payload}"


def test_service_rewind_disabled_and_concurrency():
    with StatefulModelService(StatefulFakeModel(vocab_size=16), default_rewind_depth=0) as svc:
        svc.create_session(session_id="no_rw")

        with pytest.raises(ServerError) as snap_err:
            svc.snapshot_session("no_rw")
        assert snap_err.value.status == 400
        assert snap_err.value.code == "rewind_disabled"

        with pytest.raises(ServerError) as rw_err:
            svc.rewind_session("no_rw", turns=1)
        assert rw_err.value.status == 400
        assert rw_err.value.code == "rewind_disabled"

    # Concurrent multi-session streaming stays deterministic and race-free
    results: dict[str, list[int]] = {}
    errors: list[Exception] = []

    with StatefulModelService(StatefulFakeModel(vocab_size=16)) as svc2:
        def _worker(sid: str, prompt: list[int]) -> None:
            try:
                svc2.create_session(session_id=sid)
                req = svc2.validate_stream_request(
                    sid, {"token_ids": prompt, "max_new_tokens": 6, "temperature": 0.0}
                )
                summary = svc2.stream_session(sid, req)
                results[sid] = summary.token_ids
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [
            threading.Thread(target=_worker, args=(f"t{i}", [i + 1, i + 2, i + 3]))
            for i in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

    assert not errors
    assert len(results) == 4
    # Re-run sequentially to verify bit-identical output
    with StatefulModelService(StatefulFakeModel(vocab_size=16)) as ref_svc:
        for i in range(4):
            sid = f"t{i}"
            ref_svc.create_session(session_id=sid)
            req = ref_svc.validate_stream_request(
                sid, {"token_ids": [i + 1, i + 2, i + 3], "max_new_tokens": 6, "temperature": 0.0}
            )
            assert results[sid] == ref_svc.stream_session(sid, req).token_ids


# --- 2. HTTP / SSE transport, error envelopes & lifecycle ---------------------------


def test_http_endpoints_and_error_envelopes():
    model = StatefulFakeModel(vocab_size=16)
    svc = StatefulModelService(model, max_concurrent=2, default_rewind_depth=4)

    with _RunningServer(svc) as srv:
        # GET /v1/model/info
        status, _, body = _json_request(srv.base_url, "GET", "/v1/model/info")
        assert status == 200
        assert body["vocab_size"] == 16
        assert body["supports_rewind"] is True
        assert body["lsp_masking"] is False
        assert body["max_concurrent"] == 2

        # POST /v1/sessions (empty body -> auto-generated ID)
        status, _, s_auto = _json_request(srv.base_url, "POST", "/v1/sessions")
        assert status == 201
        assert isinstance(s_auto["session_id"], str) and len(s_auto["session_id"]) > 0
        assert s_auto["supports_rewind"] is True
        assert s_auto["rewind_depth"] == 4
        assert s_auto["evicted_session_ids"] == []

        # POST /v1/sessions with explicit ID
        status, _, s_explicit = _json_request(
            srv.base_url, "POST", "/v1/sessions", {"session_id": "agent-1"}
        )
        assert status == 201
        assert s_explicit["session_id"] == "agent-1"

        # Duplicate -> 409
        status, _, err = _json_request(
            srv.base_url, "POST", "/v1/sessions", {"session_id": "agent-1"}
        )
        assert status == 409
        assert err["error"]["code"] == "session_already_exists"

        # 3rd session evicts auto session
        status, _, s3 = _json_request(
            srv.base_url, "POST", "/v1/sessions", {"session_id": "agent-2"}
        )
        assert status == 201
        assert s3["evicted_session_ids"] == [s_auto["session_id"]]

        # Unknown route -> 404
        status, _, err = _json_request(srv.base_url, "GET", "/v1/does/not/exist")
        assert status == 404
        assert err["error"]["code"] == "not_found"

        # Wrong method -> 405 with Allow header
        status, headers, err = _json_request(srv.base_url, "POST", "/v1/model/info", {})
        assert status == 405
        assert err["error"]["code"] == "method_not_allowed"
        assert headers.get("Allow") == "GET"

        # Malformed JSON -> 400
        status, _, err = _json_request(srv.base_url, "POST", "/v1/sessions", b"{not-json")
        assert status == 400
        assert err["error"]["code"] == "invalid_request"

        # Stream validation errors return JSON 404/400 before starting SSE
        status, headers, events = _sse_request(
            srv.base_url, "/v1/sessions/unknown/stream", {"token_ids": [1]}
        )
        assert status == 404
        assert "application/json" in headers.get("Content-Type", "")
        assert events[0][1]["error"]["code"] == "session_not_found"

        status, headers, events = _sse_request(
            srv.base_url, "/v1/sessions/agent-1/stream", {"token_ids": []}
        )
        assert status == 400
        assert "application/json" in headers.get("Content-Type", "")
        assert events[0][1]["error"]["code"] == "invalid_request"

        # DELETE existing and missing session
        status, _, deleted = _json_request(srv.base_url, "DELETE", "/v1/sessions/agent-2")
        assert status == 200
        assert deleted == {"session_id": "agent-2", "deleted": True}

        status, _, err = _json_request(srv.base_url, "DELETE", "/v1/sessions/agent-2")
        assert status == 404
        assert err["error"]["code"] == "session_not_found"


def test_sse_stream_prompt_with_tokenizer_and_client_disconnect():
    model = StatefulFakeModel(vocab_size=256)
    svc = StatefulModelService(model, tokenizer=ByteTokenizer())

    with _RunningServer(svc) as srv:
        status, _, created = _json_request(
            srv.base_url, "POST", "/v1/sessions", {"session_id": "tok-sess"}
        )
        assert status == 201

        # Stream using text `prompt`
        status, headers, events = _sse_request(
            srv.base_url,
            "/v1/sessions/tok-sess/stream",
            {"prompt": "abc", "max_new_tokens": 3, "temperature": 0.0},
        )
        assert status == 200
        assert "text/event-stream" in headers.get("Content-Type", "")
        assert headers.get("Cache-Control") == "no-cache"
        assert headers.get("Connection") == "close"

        token_events = [data for ev, data in events if ev == "token"]
        done_events = [data for ev, data in events if ev == "done"]
        assert len(token_events) == 3
        assert [ev["index"] for ev in token_events] == [0, 1, 2]
        assert all(isinstance(ev["text"], str) and len(ev["text"]) >= 1 for ev in token_events)
        assert len(done_events) == 1
        assert done_events[0]["prompt_tokens"] == 3
        assert done_events[0]["generated_tokens"] == 3
        assert done_events[0]["prefill_used"] is True
        assert done_events[0]["finish_reason"] == "length"

        # Simulate mid-stream client disconnect via raw TCP socket
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5.0)
        payload = json.dumps({"token_ids": [10, 11], "max_new_tokens": 20, "temperature": 0.0})
        conn.request(
            "POST",
            "/v1/sessions/tok-sess/stream",
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        assert resp.status == 200
        # Read a few bytes (first frame) and abruptly close
        _ = resp.read(32)
        conn.close()

        # Server must remain healthy and accept follow-up requests
        status, _, info = _json_request(srv.base_url, "GET", "/v1/model/info")
        assert status == 200
        assert info["active_sessions"] == 1


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX unavailable")
def test_lifecycle_unix_domain_socket():
    # macOS caps AF_UNIX paths at 104 bytes; use a short temp directory path.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="gorgon_") as short_dir:
        sock_path = Path(short_dir) / "srv.sock"
        with StatefulModelService(StatefulFakeModel(vocab_size=16)) as svc:
            server = create_server(svc, unix_socket=sock_path)
            assert stat.S_IMODE(sock_path.lstat().st_mode) == 0o600
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.connect(str(sock_path))
                    client.sendall(b"GET /v1/model/info HTTP/1.1\r\nHost: localhost\r\n\r\n")
                    raw = b""
                    while True:
                        chunk = client.recv(4096)
                        if not chunk:
                            break
                        raw += chunk
                header_bytes, body_bytes = raw.split(b"\r\n\r\n", 1)
                assert b"200 OK" in header_bytes
                payload = json.loads(body_bytes.decode("utf-8"))
                assert payload["vocab_size"] == 16
                assert payload["lsp_masking"] is False
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5.0)
        assert not sock_path.exists()

        # Refuse to unlink a pre-existing regular file at the socket path.
        regular_path = Path(short_dir) / "not_a_sock.txt"
        regular_path.write_text("keep me", encoding="utf-8")
        with StatefulModelService(StatefulFakeModel(vocab_size=16)) as svc2:
            with pytest.raises(FileExistsError):
                create_server(svc2, unix_socket=regular_path)
        assert regular_path.exists()
        assert regular_path.read_text(encoding="utf-8") == "keep me"


# --- 3. CLI tests -------------------------------------------------------------------


def test_cli_arg_parser_and_validation(tmp_path):
    cfg_path = tmp_path / "toy.yaml"
    cfg_path.write_text("d_model: 32\nn_layers: 2\n", encoding="utf-8")

    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--backend",
            "auto",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--max-concurrent",
            "4",
            "--memory-budget-mb",
            "256",
            "--rewind-depth",
            "8",
            "--max-ctx",
            "512",
            "--byte-fallback",
            "--seed",
            "7",
        ]
    )
    assert args.config == cfg_path
    assert args.backend == "auto"
    assert args.port == 0
    assert args.max_concurrent == 4
    assert args.memory_budget_mb == 256
    assert args.rewind_depth == 8
    assert args.max_ctx == 512
    assert args.byte_fallback is True
    assert args.seed == 7

    for bad_args in (
        ["--config", str(cfg_path), "--port", "-1"],
        ["--config", str(cfg_path), "--port", "70000"],
        ["--config", str(cfg_path), "--rewind-depth", "-1"],
        ["--config", str(cfg_path), "--max-concurrent", "0"],
        ["--config", str(cfg_path), "--memory-budget-mb", "0"],
        ["--config", str(cfg_path), "--max-ctx", "0"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad_args)

    # Reject conflicting --byte-fallback + --tokenizer in main()
    with pytest.raises(SystemExit):
        main(["--config", str(cfg_path), "--byte-fallback", "--tokenizer", "olmo"])


# --- 4. Portable E2E HTTP/SSE streaming & rewind parity tests -----------------------


def test_portable_streaming_and_rewind_parity_against_sessions_and_rewind():
    """Verify multi-turn HTTP/SSE streaming + snapshot/rewind matches SessionStore + SessionHistory."""
    turn1_prompt = [1, 3, 5]
    turn2_prompt = [2, 4]
    turn2b_prompt = [7, 9, 11]

    # Reference path: direct SessionStore + SessionHistory + generate
    ref_model = StatefulFakeModel(vocab_size=16)
    ref_store = SessionStore(ref_model)
    ref_store.create("ref")
    ref_hist = SessionHistory(ref_store, "ref", max_depth=8)
    greedy = partial(sampling.sample, temperature=0.0)

    ref_t1 = generate(
        ref_store, "ref", turn1_prompt, sampler=greedy, max_new_tokens=5, prefill=True
    )
    ref_snap1 = ref_hist.commit_turn()
    ref_t2 = generate(
        ref_store, "ref", turn2_prompt, sampler=greedy, max_new_tokens=5, prefill=False
    )
    ref_snap2 = ref_hist.commit_turn()
    assert ref_hist.rewind_to(ref_snap1) == ref_snap1
    ref_t2b = generate(
        ref_store, "ref", turn2b_prompt, sampler=greedy, max_new_tokens=5, prefill=False
    )
    # Rewind to ref_snap2 then walk 1 turn back to ref_snap1 via rewind_turns(1)
    assert ref_hist.rewind_to(ref_snap2) == ref_snap2
    assert ref_hist.rewind_turns(1) == ref_snap1
    ref_t2c = generate(
        ref_store, "ref", turn2b_prompt, sampler=greedy, max_new_tokens=5, prefill=False
    )
    assert ref_t2b == ref_t2c

    # Server path over live HTTP/SSE
    srv_model = StatefulFakeModel(vocab_size=16)
    svc = StatefulModelService(srv_model, default_rewind_depth=8)

    with _RunningServer(svc) as srv:
        status, _, _ = _json_request(
            srv.base_url, "POST", "/v1/sessions", {"session_id": "s1"}
        )
        assert status == 201

        # Turn 1: fresh session uses prefill
        status, _, ev1 = _sse_request(
            srv.base_url,
            "/v1/sessions/s1/stream",
            {"token_ids": turn1_prompt, "max_new_tokens": 5, "temperature": 0.0},
        )
        assert status == 200
        srv_t1 = [d["token_id"] for e, d in ev1 if e == "token"]
        done1 = [d for e, d in ev1 if e == "done"][0]
        assert done1["prefill_used"] is True
        assert done1["prompt_tokens"] == len(turn1_prompt)
        assert srv_t1 == ref_t1
        assert srv_model.prefill_calls == 1

        # Snapshot 1
        status, _, snap1 = _json_request(srv.base_url, "POST", "/v1/sessions/s1/snapshot")
        assert status == 200
        assert snap1["snapshot_id"] == ref_snap1

        # Turn 2: live session uses stateful parallel prefill (`prefill_with_state`, #555)
        status, _, ev2 = _sse_request(
            srv.base_url,
            "/v1/sessions/s1/stream",
            {"token_ids": turn2_prompt, "max_new_tokens": 5, "temperature": 0.0},
        )
        assert status == 200
        srv_t2 = [d["token_id"] for e, d in ev2 if e == "token"]
        done2 = [d for e, d in ev2 if e == "done"][0]
        assert done2["prefill_used"] is True
        assert srv_t2 == ref_t2
        assert srv_model.prefill_calls == 1
        assert srv_model.prefill_with_state_calls == 1

        # Snapshot 2
        status, _, snap2 = _json_request(srv.base_url, "POST", "/v1/sessions/s1/snapshot")
        assert status == 200
        assert snap2["snapshot_id"] == ref_snap2

        # Rewind to Snapshot 1 by snapshot_id and branch (Turn 2b)
        status, _, rw1 = _json_request(
            srv.base_url,
            "POST",
            "/v1/sessions/s1/rewind",
            {"snapshot_id": snap1["snapshot_id"]},
        )
        assert status == 200
        assert rw1["snapshot_id"] == ref_snap1

        status, _, ev2b = _sse_request(
            srv.base_url,
            "/v1/sessions/s1/stream",
            {"token_ids": turn2b_prompt, "max_new_tokens": 5, "temperature": 0.0},
        )
        assert status == 200
        srv_t2b = [d["token_id"] for e, d in ev2b if e == "token"]
        done2b = [d for e, d in ev2b if e == "done"][0]
        assert done2b["prefill_used"] is True
        assert srv_model.prefill_with_state_calls == 2
        assert srv_t2b == ref_t2b

        # Rewind to Snapshot 2, then relative turns=1 -> lands back on Snapshot 1
        status, _, _ = _json_request(
            srv.base_url,
            "POST",
            "/v1/sessions/s1/rewind",
            {"snapshot_id": snap2["snapshot_id"]},
        )
        assert status == 200
        status, _, rw_rel = _json_request(
            srv.base_url,
            "POST",
            "/v1/sessions/s1/rewind",
            {"turns": 1},
        )
        assert status == 200
        assert rw_rel["snapshot_id"] == ref_snap1

        # Second branch from Snapshot 1 proves snapshot immutability
        status, _, ev2c = _sse_request(
            srv.base_url,
            "/v1/sessions/s1/stream",
            {"token_ids": turn2b_prompt, "max_new_tokens": 5, "temperature": 0.0},
        )
        assert status == 200
        srv_t2c = [d["token_id"] for e, d in ev2c if e == "token"]
        assert srv_t2c == srv_t2b == ref_t2c


def test_portable_delta_ingest_eos_seeded_sampling_and_repetition_rewind():
    """Verify max_new_tokens=0 delta ingest, eos_ids stop, seeded sampling, and repetition rewind."""
    svc = StatefulModelService(StatefulFakeModel(vocab_size=16), default_rewind_depth=2)

    with _RunningServer(svc) as srv:
        status, _, _ = _json_request(
            srv.base_url, "POST", "/v1/sessions", {"session_id": "edge"}
        )
        assert status == 201

        # 1) max_new_tokens=0 consumes delta into state with 0 emitted tokens
        status, _, ev0 = _sse_request(
            srv.base_url,
            "/v1/sessions/edge/stream",
            {"token_ids": [1, 2, 3], "max_new_tokens": 0, "temperature": 0.0},
        )
        assert status == 200
        assert [d for e, d in ev0 if e == "token"] == []
        done0 = [d for e, d in ev0 if e == "done"][0]
        assert done0["generated_tokens"] == 0
        assert done0["prompt_tokens"] == 3
        assert done0["prefill_used"] is True
        assert done0["finish_reason"] == "length"

        # Snapshot after delta ingest
        status, _, snap0 = _json_request(srv.base_url, "POST", "/v1/sessions/edge/snapshot")
        assert status == 200

        # 2) Seeded sampling parity
        status, _, ev_s1 = _sse_request(
            srv.base_url,
            "/v1/sessions/edge/stream",
            {
                "token_ids": [4],
                "max_new_tokens": 6,
                "temperature": 0.8,
                "top_k": 5,
                "top_p": 0.9,
                "seed": 1234,
                "repetition_penalty": 1.4,
                "no_repeat_ngram_size": 2,
            },
        )
        assert status == 200
        branch_a = [d["token_id"] for e, d in ev_s1 if e == "token"]
        assert len(branch_a) == 6

        # Rewind to snap0 and re-run with identical seed & repetition controls:
        # must match branch_a bit-for-bit (proves _session_tokens was restored too!).
        status, _, _ = _json_request(
            srv.base_url,
            "POST",
            "/v1/sessions/edge/rewind",
            {"snapshot_id": snap0["snapshot_id"]},
        )
        assert status == 200

        status, _, ev_s2 = _sse_request(
            srv.base_url,
            "/v1/sessions/edge/stream",
            {
                "token_ids": [4],
                "max_new_tokens": 6,
                "temperature": 0.8,
                "top_k": 5,
                "top_p": 0.9,
                "seed": 1234,
                "repetition_penalty": 1.4,
                "no_repeat_ngram_size": 2,
            },
        )
        assert status == 200
        branch_b = [d["token_id"] for e, d in ev_s2 if e == "token"]
        assert branch_b == branch_a

        # 3) EOS stop: stop on the 3rd token of branch_a without emitting it
        status, _, _ = _json_request(
            srv.base_url,
            "POST",
            "/v1/sessions/edge/rewind",
            {"snapshot_id": snap0["snapshot_id"]},
        )
        assert status == 200
        eos_target = branch_a[2]
        status, _, ev_eos = _sse_request(
            srv.base_url,
            "/v1/sessions/edge/stream",
            {
                "token_ids": [4],
                "max_new_tokens": 6,
                "temperature": 0.8,
                "top_k": 5,
                "top_p": 0.9,
                "seed": 1234,
                "repetition_penalty": 1.4,
                "no_repeat_ngram_size": 2,
                "eos_ids": [eos_target],
            },
        )
        assert status == 200
        eos_tokens = [d["token_id"] for e, d in ev_eos if e == "token"]
        done_eos = [d for e, d in ev_eos if e == "done"][0]
        assert eos_target not in eos_tokens
        assert eos_tokens == branch_a[: branch_a.index(eos_target)]
        assert done_eos["finish_reason"] == "eos"

        # 4) LRU snapshot eviction (rewind_depth=2) and rewind validation errors
        status, _, snap1 = _json_request(srv.base_url, "POST", "/v1/sessions/edge/snapshot")
        assert status == 200
        status, _, snap2 = _json_request(srv.base_url, "POST", "/v1/sessions/edge/snapshot")
        assert status == 200
        assert snap0["snapshot_id"] not in snap2["retained_snapshots"]

        # Requesting evicted snapshot -> 404 snapshot_not_found
        status, _, err = _json_request(
            srv.base_url,
            "POST",
            "/v1/sessions/edge/rewind",
            {"snapshot_id": snap0["snapshot_id"]},
        )
        assert status == 404
        assert err["error"]["code"] == "snapshot_not_found"

        # Invalid rewind payloads -> 400 invalid_rewind
        for bad_rw in (
            {},
            {"snapshot_id": snap1["snapshot_id"], "turns": 1},
            {"turns": 0},
            {"turns": 10},  # past retained depth
        ):
            status, _, err = _json_request(
                srv.base_url, "POST", "/v1/sessions/edge/rewind", bad_rw
            )
            assert status == 400
            assert err["error"]["code"] == "invalid_rewind"


# --- 5. Real-backend parity tests (MLX & CUDA/torch when installed) -----------------


def _tiny_real_config() -> MambaConfig:
    return MambaConfig(
        d_model=32,
        n_layers=2,
        head_dim=16,
        d_state=8,
        d_conv=4,
        vocab_size=32,
        seq_len=32,
        precision="fp32",
    )


def _assert_real_backend_parity(backend_name: str) -> None:
    from src.model.backend import get_backend

    backend = get_backend(backend_name)
    backend.seed(42)
    cfg = _tiny_real_config()
    model = backend.model_cls(cfg)

    turn1 = [1, 4, 7, 2]
    turn2 = [5, 8]
    turn2b = [3, 6, 9]
    greedy = partial(sampling.sample, temperature=0.0)

    # Direct SessionStore + SessionHistory reference
    ref_store = SessionStore(model)
    ref_store.create("ref")
    ref_hist = SessionHistory(ref_store, "ref", max_depth=8)
    ref_t1 = generate(
        ref_store, "ref", turn1, sampler=greedy, to_numpy=backend.to_numpy,
        max_new_tokens=4, prefill=True, adaptive_reasoning=False,
    )
    snap_id = ref_hist.commit_turn()
    ref_t2 = generate(
        ref_store, "ref", turn2, sampler=greedy, to_numpy=backend.to_numpy,
        max_new_tokens=4, prefill=False, adaptive_reasoning=False,
    )
    ref_hist.rewind_to(snap_id)
    ref_t2b = generate(
        ref_store, "ref", turn2b, sampler=greedy, to_numpy=backend.to_numpy,
        max_new_tokens=4, prefill=False, adaptive_reasoning=False,
    )

    # HTTP/SSE server over the exact same real model instance
    svc = StatefulModelService(
        model,
        to_numpy=backend.to_numpy,
        backend_name=backend.name,
        default_rewind_depth=8,
    )
    with _RunningServer(svc) as srv:
        status, _, info = _json_request(srv.base_url, "GET", "/v1/model/info")
        assert status == 200
        assert info["backend"] == backend.name
        assert info["vocab_size"] == cfg.vocab_size

        status, _, _ = _json_request(
            srv.base_url, "POST", "/v1/sessions", {"session_id": "real"}
        )
        assert status == 201

        _, _, ev1 = _sse_request(
            srv.base_url,
            "/v1/sessions/real/stream",
            {"token_ids": turn1, "max_new_tokens": 4, "temperature": 0.0},
        )
        srv_t1 = [d["token_id"] for e, d in ev1 if e == "token"]
        assert srv_t1 == ref_t1

        _, _, snap = _json_request(srv.base_url, "POST", "/v1/sessions/real/snapshot")

        _, _, ev2 = _sse_request(
            srv.base_url,
            "/v1/sessions/real/stream",
            {"token_ids": turn2, "max_new_tokens": 4, "temperature": 0.0},
        )
        srv_t2 = [d["token_id"] for e, d in ev2 if e == "token"]
        assert srv_t2 == ref_t2

        status, _, _ = _json_request(
            srv.base_url,
            "POST",
            "/v1/sessions/real/rewind",
            {"snapshot_id": snap["snapshot_id"]},
        )
        assert status == 200

        _, _, ev2b = _sse_request(
            srv.base_url,
            "/v1/sessions/real/stream",
            {"token_ids": turn2b, "max_new_tokens": 4, "temperature": 0.0},
        )
        srv_t2b = [d["token_id"] for e, d in ev2b if e == "token"]
        assert srv_t2b == ref_t2b

        # Rewind a second time to verify real backend snapshot immutability
        status, _, _ = _json_request(
            srv.base_url,
            "POST",
            "/v1/sessions/real/rewind",
            {"snapshot_id": snap["snapshot_id"]},
        )
        assert status == 200
        _, _, ev2c = _sse_request(
            srv.base_url,
            "/v1/sessions/real/stream",
            {"token_ids": turn2b, "max_new_tokens": 4, "temperature": 0.0},
        )
        srv_t2c = [d["token_id"] for e, d in ev2c if e == "token"]
        assert srv_t2c == ref_t2b


try:
    import importlib.util as _importlib_util

    _HAVE_MLX = _importlib_util.find_spec("mlx") is not None
    _HAVE_TORCH = _importlib_util.find_spec("torch") is not None
except Exception:  # pragma: no cover
    _HAVE_MLX = False
    _HAVE_TORCH = False


@pytest.mark.skipif(not _HAVE_MLX, reason="mlx unavailable")
def test_backend_mlx_http_sse_and_rewind_parity():
    _assert_real_backend_parity("mlx")


@pytest.mark.skipif(not _HAVE_TORCH, reason="torch unavailable")
def test_backend_cuda_cpu_http_sse_and_rewind_parity():
    _assert_real_backend_parity("cuda")


# --- 6. Adversarial E2E edge cases & formal state-machine invariants ----------------


def _raw_http_exchange(
    port: int,
    raw_request: bytes,
    *,
    shutdown_write: bool = False,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    """Send raw HTTP bytes over TCP and parse status, headers, and JSON body."""
    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
        sock.sendall(raw_request)
        if shutdown_write:
            sock.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
    raw = b"".join(chunks)
    head, body = raw.split(b"\r\n\r\n", 1)
    lines = head.decode("iso-8859-1").split("\r\n")
    status = int(lines[0].split(" ", 2)[1])
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip()] = v.strip()
    return status, headers, json.loads(body.decode("utf-8"))


def test_adversarial_http_protocol_and_validation_edges():
    """Probe malformed HTTP framing, chunked bodies, routing edges, and fresh-session rewind."""
    svc = StatefulModelService(StatefulFakeModel(vocab_size=16), max_concurrent=2, default_rewind_depth=3)

    with _RunningServer(svc) as srv:
        # 1) Create session via Transfer-Encoding: chunked (must NOT silently ignore body)
        chunk_body = b'{"session_id":"chunked-s"}'
        chunked_req = (
            b"POST /v1/sessions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"Content-Type: application/json\r\n\r\n"
            + f"{len(chunk_body):x}\r\n".encode("ascii")
            + chunk_body
            + b"\r\n0\r\n\r\n"
        )
        status, _, created = _raw_http_exchange(srv.port, chunked_req)
        assert status == 201
        assert created["session_id"] == "chunked-s"

        # 2) Negative seed rejected with 400 BEFORE SSE starts
        status, headers, events = _sse_request(
            srv.base_url,
            "/v1/sessions/chunked-s/stream",
            {"token_ids": [1, 2], "max_new_tokens": 2, "temperature": 0.7, "seed": -1},
        )
        assert status == 400
        assert "application/json" in headers.get("Content-Type", "")
        assert events[0][1]["error"]["code"] == "invalid_request"

        # 3) Interior empty path segments return 404 (not falsely matched as session_item 405)
        for bad_path in ("/v1/sessions//stream", "/v1/sessions//snapshot", "/v1/sessions//rewind"):
            status, _, err = _json_request(srv.base_url, "POST", bad_path, {})
            assert status == 404, f"expected 404 for {bad_path}, got {status}"
            assert err["error"]["code"] == "not_found"

        # 4) OPTIONS returns 405 JSON with Allow; unsupported TRACE returns 501 JSON (never HTML)
        status, headers, err = _raw_http_exchange(
            srv.port,
            b"OPTIONS /v1/model/info HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        )
        assert status == 405
        assert headers.get("Allow") == "GET"
        assert err["error"]["code"] == "method_not_allowed"

        status, headers, err = _raw_http_exchange(
            srv.port,
            b"TRACE /v1/model/info HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        )
        assert status == 501
        assert "application/json" in headers.get("Content-Type", "")
        assert err["error"]["code"] == "http_error"

        # 5) Non-UTF-8 body, non-object JSON body, invalid/oversized/duplicate Content-Length
        status, _, err = _json_request(srv.base_url, "POST", "/v1/sessions", b"\xff\xfe")
        assert status == 400 and err["error"]["code"] == "invalid_request"

        status, _, err = _json_request(srv.base_url, "POST", "/v1/sessions", b"[1,2,3]")
        assert status == 400 and err["error"]["code"] == "invalid_request"

        for bad_headers in (
            b"Content-Length: not-a-number\r\n",
            b"Content-Length: -5\r\n",
            b"Content-Length: 999999999\r\n",
            b"Content-Length: 2\r\nContent-Length: 2\r\n",
        ):
            raw_req = (
                b"POST /v1/sessions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                + bad_headers
                + b"\r\n{}"
            )
            status, _, err = _raw_http_exchange(srv.port, raw_req)
            assert status == 400
            assert err["error"]["code"] == "invalid_request"

        # 5b) Truncated Content-Length body (client closes write side early) -> 400
        truncated_req = (
            b"POST /v1/sessions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Length: 50\r\n"
            b"Content-Type: application/json\r\n\r\n"
            b'{"session_id":"short"}'
        )
        status, _, err = _raw_http_exchange(srv.port, truncated_req, shutdown_write=True)
        assert status == 400
        assert err["error"]["code"] == "invalid_request"

        # 5c) Excessive chunked trailers (>100 lines) and unterminated chunk-size line -> 400
        excessive_trailers = (
            b"POST /v1/sessions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"Content-Type: application/json\r\n\r\n"
            b"2\r\n{}\r\n0\r\n"
            + (b"X-Trailer: val\r\n" * 105)
            + b"\r\n"
        )
        status, _, err = _raw_http_exchange(srv.port, excessive_trailers)
        assert status == 400
        assert err["error"]["code"] == "invalid_request"

        unterminated_chunk_line = (
            b"POST /v1/sessions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n"
            b"2"
        )
        status, _, err = _raw_http_exchange(
            srv.port, unterminated_chunk_line, shutdown_write=True
        )
        assert status == 400
        assert err["error"]["code"] == "invalid_request"

        # 6) Rewind before any snapshot, and 404 precedence on unknown session with bad rewind body
        status, _, err = _json_request(
            srv.base_url, "POST", "/v1/sessions/chunked-s/rewind", {"turns": 1}
        )
        assert status == 400 and err["error"]["code"] == "invalid_rewind"

        status, _, err = _json_request(
            srv.base_url, "POST", "/v1/sessions/chunked-s/rewind", {"snapshot_id": 0}
        )
        assert status == 404 and err["error"]["code"] == "snapshot_not_found"

        status, _, err = _json_request(
            srv.base_url, "POST", "/v1/sessions/does-not-exist/rewind", {"turns": 0}
        )
        assert status == 404 and err["error"]["code"] == "session_not_found"

        # 7) Snapshot on fresh un-prefilled session -> stream -> rewind -> re-stream matches Turn 1
        status, _, fresh_snap = _json_request(
            srv.base_url, "POST", "/v1/sessions/chunked-s/snapshot"
        )
        assert status == 200
        status, _, ev_t1 = _sse_request(
            srv.base_url,
            "/v1/sessions/chunked-s/stream",
            {"token_ids": [2, 5, 8], "max_new_tokens": 5, "temperature": 0.0},
        )
        assert status == 200
        toks_t1 = [d["token_id"] for e, d in ev_t1 if e == "token"]
        done_t1 = [d for e, d in ev_t1 if e == "done"][0]
        assert done_t1["prefill_used"] is True

        status, _, rw = _json_request(
            srv.base_url,
            "POST",
            "/v1/sessions/chunked-s/rewind",
            {"snapshot_id": fresh_snap["snapshot_id"]},
        )
        assert status == 200 and rw["snapshot_id"] == fresh_snap["snapshot_id"]

        status, _, ev_t1b = _sse_request(
            srv.base_url,
            "/v1/sessions/chunked-s/stream",
            {"token_ids": [2, 5, 8], "max_new_tokens": 5, "temperature": 0.0},
        )
        assert status == 200
        toks_t1b = [d["token_id"] for e, d in ev_t1b if e == "token"]
        done_t1b = [d for e, d in ev_t1b if e == "done"][0]
        assert done_t1b["prefill_used"] is True
        assert toks_t1b == toks_t1

        # 8) Delete and re-create same session_id starts fresh with empty rewind history
        status, _, _ = _json_request(srv.base_url, "DELETE", "/v1/sessions/chunked-s")
        assert status == 200
        status, _, _ = _json_request(
            srv.base_url, "POST", "/v1/sessions", {"session_id": "chunked-s"}
        )
        assert status == 201
        status, _, err = _json_request(
            srv.base_url, "POST", "/v1/sessions/chunked-s/rewind", {"turns": 1}
        )
        assert status == 400 and err["error"]["code"] == "invalid_rewind"
        status, _, ev_reborn = _sse_request(
            srv.base_url,
            "/v1/sessions/chunked-s/stream",
            {"token_ids": [2, 5, 8], "max_new_tokens": 5, "temperature": 0.0},
        )
        assert [d for e, d in ev_reborn if e == "done"][0]["prefill_used"] is True
        assert [d["token_id"] for e, d in ev_reborn if e == "token"] == toks_t1


def test_adversarial_concurrency_and_disconnect_coherence():
    """Verify mid-SSE disconnect leaves session coherent and concurrent mixed HTTP calls never deadlock."""
    svc = StatefulModelService(StatefulFakeModel(vocab_size=16), max_concurrent=4, default_rewind_depth=8)

    with _RunningServer(svc) as srv:
        status, _, _ = _json_request(
            srv.base_url, "POST", "/v1/sessions", {"session_id": "disc"}
        )
        assert status == 201
        # Seed and snapshot before disconnect
        status, _, _ = _sse_request(
            srv.base_url,
            "/v1/sessions/disc/stream",
            {"token_ids": [1, 2, 3], "max_new_tokens": 2, "temperature": 0.0},
        )
        assert status == 200
        status, _, snap = _json_request(srv.base_url, "POST", "/v1/sessions/disc/snapshot")
        assert status == 200

        # Abruptly disconnect mid-stream
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/sessions/disc/stream",
            body=json.dumps({"token_ids": [4, 5], "max_new_tokens": 40, "temperature": 0.0}),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        assert resp.status == 200
        _ = resp.read(24)
        conn.close()

        # Rewind on the same session must recover cleanly without deadlock and match a fresh branch
        status, _, rw = _json_request(
            srv.base_url,
            "POST",
            "/v1/sessions/disc/rewind",
            {"snapshot_id": snap["snapshot_id"]},
        )
        assert status == 200
        status, _, ev_after = _sse_request(
            srv.base_url,
            "/v1/sessions/disc/stream",
            {"token_ids": [6, 7], "max_new_tokens": 4, "temperature": 0.0},
        )
        assert status == 200
        branch_after = [d["token_id"] for e, d in ev_after if e == "token"]
        assert len(branch_after) == 4

        # Concurrent mixed HTTP operations on shared & distinct sessions
        for sid in ("c1", "c2"):
            status, _, _ = _json_request(
                srv.base_url, "POST", "/v1/sessions", {"session_id": sid}
            )
            assert status == 201

        errors: list[str] = []

        def _hammer(worker_idx: int) -> None:
            sid = "c1" if worker_idx % 2 == 0 else "c2"
            try:
                for step in range(4):
                    st, _, evs = _sse_request(
                        srv.base_url,
                        f"/v1/sessions/{sid}/stream",
                        {
                            "token_ids": [(worker_idx + step) % 15 + 1],
                            "max_new_tokens": 2,
                            "temperature": 0.0,
                        },
                    )
                    if st != 200 or not any(e == "done" for e, _ in evs):
                        errors.append(f"stream failed: st={st} evs={evs}")
                    st_snap, _, snap_res = _json_request(
                        srv.base_url, "POST", f"/v1/sessions/{sid}/snapshot"
                    )
                    if st_snap != 200 or "snapshot_id" not in snap_res:
                        errors.append(f"snapshot failed: {st_snap} {snap_res}")
                    st_info, _, _ = _json_request(srv.base_url, "GET", "/v1/model/info")
                    if st_info != 200:
                        errors.append(f"info failed: {st_info}")
            except Exception as exc:  # pragma: no cover
                errors.append(repr(exc))

        threads = [threading.Thread(target=_hammer, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            assert not t.is_alive(), "worker thread deadlocked"
        assert not errors


def test_formal_state_machine_parity_and_snapshot_immutability():
    """Property/state-machine check: 60+ randomized transitions match SessionStore+SessionHistory."""
    rng = np.random.default_rng(20260417)
    vocab_size = 16
    max_concurrent = 3
    rewind_depth = 3
    session_pool = ["s0", "s1", "s2", "s3", "s4"]

    # Reference oracle: direct SessionStore + SessionHistory + token context tracking
    ref_model = StatefulFakeModel(vocab_size=vocab_size)
    ref_store = SessionStore(ref_model, max_concurrent=max_concurrent)
    ref_histories: dict[str, SessionHistory] = {}
    ref_fresh: dict[str, bool] = {}
    ref_tokens: dict[str, list[int]] = {}
    ref_snap_tokens: dict[str, dict[int, list[int]]] = {}

    srv_model = StatefulFakeModel(vocab_size=vocab_size)
    svc = StatefulModelService(
        srv_model,
        max_concurrent=max_concurrent,
        default_rewind_depth=rewind_depth,
    )

    with _RunningServer(svc) as srv:
        for step_idx in range(64):
            live_sids = ref_store.session_ids()
            op = str(
                rng.choice(
                    ["create", "stream", "snapshot", "rewind_id", "rewind_turns", "delete"],
                    p=[0.18, 0.34, 0.20, 0.12, 0.10, 0.06],
                )
            )

            if op == "create" or not live_sids:
                sid = str(rng.choice(session_pool))
                status, _, body = _json_request(
                    srv.base_url, "POST", "/v1/sessions", {"session_id": sid}
                )
                if sid in ref_store:
                    assert status == 409
                    assert body["error"]["code"] == "session_already_exists"
                else:
                    evicted = ref_store.create(sid)
                    for ev in evicted:
                        ref_histories.pop(ev, None)
                        ref_fresh.pop(ev, None)
                        ref_tokens.pop(ev, None)
                        ref_snap_tokens.pop(ev, None)
                    ref_histories[sid] = SessionHistory(ref_store, sid, max_depth=rewind_depth)
                    ref_fresh[sid] = True
                    ref_tokens[sid] = []
                    ref_snap_tokens[sid] = {}
                    assert status == 201
                    assert body["session_id"] == sid
                    assert body["evicted_session_ids"] == evicted

            elif op == "stream":
                sid = str(rng.choice(live_sids))
                prompt = [int(x) for x in rng.integers(0, vocab_size, size=int(rng.integers(1, 4)))]
                max_new = int(rng.choice([0, 2, 4]))
                use_sampling = bool(rng.integers(0, 2))
                temp = 0.7 if use_sampling else 0.0
                rep_pen = 1.3 if use_sampling else 1.0
                seed = int(rng.integers(0, 10000)) if use_sampling else None

                req_payload: dict[str, Any] = {
                    "token_ids": prompt,
                    "max_new_tokens": max_new,
                    "temperature": temp,
                    "repetition_penalty": rep_pen,
                }
                if seed is not None:
                    req_payload["seed"] = seed

                status, _, events = _sse_request(
                    srv.base_url, f"/v1/sessions/{sid}/stream", req_payload
                )
                assert status == 200
                srv_toks = [d["token_id"] for e, d in events if e == "token"]
                done = [d for e, d in events if e == "done"][0]

                # Execute exact reference transition
                ref_use_prefill = ref_fresh[sid]
                prior = list(ref_tokens[sid])
                ref_rng = np.random.default_rng(seed)

                def _ref_sampler(logits: np.ndarray, previous_tokens: Any = None) -> int:
                    ctx = prior + list(previous_tokens) if previous_tokens is not None else prior
                    return sampling.sample(
                        logits,
                        temperature=temp,
                        rng=ref_rng,
                        previous_tokens=ctx,
                        repetition_penalty=rep_pen,
                    )

                ref_toks = generate(
                    ref_store,
                    sid,
                    prompt,
                    sampler=_ref_sampler,
                    max_new_tokens=max_new,
                    pass_context=True,
                    prefill=ref_use_prefill,
                    adaptive_reasoning=False,
                )
                ref_fresh[sid] = False
                ref_tokens[sid].extend(prompt)
                ref_tokens[sid].extend(ref_toks)

                assert srv_toks == ref_toks, f"step {step_idx} token divergence on {sid}"
                assert done["prefill_used"] is True
                assert done["prompt_tokens"] == len(prompt)
                assert done["generated_tokens"] == len(ref_toks)
                assert done["finish_reason"] == "length"

            elif op == "snapshot":
                sid = str(rng.choice(live_sids))
                status, _, body = _json_request(
                    srv.base_url, "POST", f"/v1/sessions/{sid}/snapshot"
                )
                assert status == 200
                hist = ref_histories[sid]
                snap_id = hist.commit_turn()
                retained = hist.retained_ids()
                retained_set = set(retained)
                for stale in [k for k in ref_snap_tokens[sid] if k not in retained_set]:
                    del ref_snap_tokens[sid][stale]
                ref_snap_tokens[sid][snap_id] = list(ref_tokens[sid])

                assert body["snapshot_id"] == snap_id
                assert body["depth"] == hist.depth()
                assert body["retained_snapshots"] == retained
                # Internal snapshot token map stays strictly bounded by rewind_depth
                assert len(svc._snapshot_tokens[sid]) <= rewind_depth

            elif op == "rewind_id":
                sid = str(rng.choice(live_sids))
                hist = ref_histories[sid]
                retained = hist.retained_ids()
                # Pick either a retained snapshot or a definitely-missing ID
                target_id = int(rng.choice(retained)) if (retained and rng.random() < 0.8) else 9999
                status, _, body = _json_request(
                    srv.base_url,
                    "POST",
                    f"/v1/sessions/{sid}/rewind",
                    {"snapshot_id": target_id},
                )
                if target_id not in retained:
                    assert status == 404
                    assert body["error"]["code"] == "snapshot_not_found"
                else:
                    landed = hist.rewind_to(target_id)
                    ref_fresh[sid] = False
                    ref_tokens[sid] = list(ref_snap_tokens[sid][landed])
                    assert status == 200
                    assert body["snapshot_id"] == landed
                    assert body["depth"] == hist.depth()
                    assert body["retained_snapshots"] == hist.retained_ids()

            elif op == "rewind_turns":
                sid = str(rng.choice(live_sids))
                hist = ref_histories[sid]
                turns = int(rng.integers(1, rewind_depth + 1))
                status, _, body = _json_request(
                    srv.base_url,
                    "POST",
                    f"/v1/sessions/{sid}/rewind",
                    {"turns": turns},
                )
                if hist.depth() - 1 < turns:
                    assert status == 400
                    assert body["error"]["code"] == "invalid_rewind"
                else:
                    landed = hist.rewind_turns(turns)
                    ref_fresh[sid] = False
                    ref_tokens[sid] = list(ref_snap_tokens[sid][landed])
                    assert status == 200
                    assert body["snapshot_id"] == landed
                    assert body["depth"] == hist.depth()
                    assert body["retained_snapshots"] == hist.retained_ids()

            elif op == "delete":
                sid = str(rng.choice(live_sids))
                status, _, body = _json_request(srv.base_url, "DELETE", f"/v1/sessions/{sid}")
                ref_store.remove(sid)
                ref_histories.pop(sid, None)
                ref_fresh.pop(sid, None)
                ref_tokens.pop(sid, None)
                ref_snap_tokens.pop(sid, None)
                assert status == 200
                assert body == {"session_id": sid, "deleted": True}

            # Global invariant after every transition: active session count matches oracle
            st_info, _, info = _json_request(srv.base_url, "GET", "/v1/model/info")
            assert st_info == 200
            assert info["active_sessions"] == len(ref_store)

        # Final zero-aliasing / snapshot immutability invariant check on every retained snapshot
        for sid in ref_store.session_ids():
            for snap_id in ref_histories[sid].retained_ids():
                st1, _, _ = _json_request(
                    srv.base_url, "POST", f"/v1/sessions/{sid}/rewind", {"snapshot_id": snap_id}
                )
                assert st1 == 200
                _, _, ev_a = _sse_request(
                    srv.base_url,
                    f"/v1/sessions/{sid}/stream",
                    {"token_ids": [1, 4], "max_new_tokens": 4, "temperature": 0.6, "seed": 77, "repetition_penalty": 1.3},
                )
                toks_a = [d["token_id"] for e, d in ev_a if e == "token"]

                st2, _, _ = _json_request(
                    srv.base_url, "POST", f"/v1/sessions/{sid}/rewind", {"snapshot_id": snap_id}
                )
                assert st2 == 200
                _, _, ev_b = _sse_request(
                    srv.base_url,
                    f"/v1/sessions/{sid}/stream",
                    {"token_ids": [1, 4], "max_new_tokens": 4, "temperature": 0.6, "seed": 77, "repetition_penalty": 1.3},
                )
                toks_b = [d["token_id"] for e, d in ev_b if e == "token"]
                assert toks_a == toks_b, f"snapshot {snap_id} on {sid} was mutated by first branch"


# --- 7. Phase 3 (#555): Token-quantum interleaving, stateful prefill, KV budgeting --


def test_concurrent_streams_interleave_across_token_quanta():
    """Concurrent /v1/sessions/{id}/stream clients interleave without head-of-line blocking (#555)."""
    import time

    model = StatefulFakeModel(vocab_size=16)
    svc = StatefulModelService(model, max_concurrent=4, token_quantum=2)

    prompts = {
        "c0": [1, 2, 3],
        "c1": [4, 5, 6],
        "c2": [7, 8, 9],
    }

    # Compute isolated reference outputs first.
    ref_outputs: dict[str, list[int]] = {}
    with StatefulModelService(StatefulFakeModel(vocab_size=16), token_quantum=2) as ref_svc:
        for sid, prompt in prompts.items():
            ref_svc.create_session(session_id=sid)
            req = ref_svc.validate_stream_request(
                sid, {"token_ids": prompt, "max_new_tokens": 10, "temperature": 0.0}
            )
            ref_outputs[sid] = ref_svc.stream_session(sid, req).token_ids

    arrival_log: list[tuple[str, int]] = []
    log_lock = threading.Lock()
    start_barrier = threading.Barrier(len(prompts))
    results: dict[str, list[int]] = {}
    errors: list[Exception] = []

    with svc:
        for sid in prompts:
            svc.create_session(session_id=sid)

        def _client(sid: str, prompt: list[int]) -> None:
            try:
                req = svc.validate_stream_request(
                    sid, {"token_ids": prompt, "max_new_tokens": 10, "temperature": 0.0}
                )
                start_barrier.wait(timeout=5.0)

                def _on_tok(ev: dict[str, Any]) -> bool:
                    with log_lock:
                        arrival_log.append((sid, ev["index"]))
                    # Simulate realistic client SSE socket flush latency off the worker thread
                    # so peers acquire the affinity worker between quanta.
                    time.sleep(0.004)
                    return True

                summary = svc.stream_session(sid, req, on_token=_on_tok)
                assert summary.prefill_used is True
                results[sid] = summary.token_ids
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [
            threading.Thread(target=_client, args=(sid, prompt))
            for sid, prompt in prompts.items()
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)

    assert not errors
    # Zero cross-contamination: bit-identical token sequences to isolated runs.
    assert results == ref_outputs
    # Single-thread MLX/Metal affinity preserved across all concurrent calls.
    assert len(model.worker_thread_ids) == 1
    # Genuine interleaving: count transitions between distinct sessions in arrival_log.
    switches = sum(
        1 for i in range(1, len(arrival_log)) if arrival_log[i][0] != arrival_log[i - 1][0]
    )
    assert switches >= 3, f"expected interleaved quanta across sessions, got switches={switches}"


def test_legacy_model_falls_back_to_step_on_subsequent_turn():
    """Legacy model lacking `prefill_with_state` falls back to step (`prefill_used=False`)."""
    svc = StatefulModelService(LegacyStatefulFakeModel(vocab_size=16), default_rewind_depth=4)
    with _RunningServer(svc) as srv:
        status, _, _ = _json_request(srv.base_url, "POST", "/v1/sessions", {"session_id": "leg"})
        assert status == 201
        status, _, ev1 = _sse_request(
            srv.base_url,
            "/v1/sessions/leg/stream",
            {"token_ids": [1, 2, 3], "max_new_tokens": 4, "temperature": 0.0},
        )
        assert status == 200
        assert [d for e, d in ev1 if e == "done"][0]["prefill_used"] is True

        status, _, ev2 = _sse_request(
            srv.base_url,
            "/v1/sessions/leg/stream",
            {"token_ids": [4, 5], "max_new_tokens": 4, "temperature": 0.0},
        )
        assert status == 200
        assert [d for e, d in ev2 if e == "done"][0]["prefill_used"] is False


def test_mid_stream_disconnect_does_not_block_peer_stream():
    """Disconnecting one client mid-stream halts it cleanly without delaying a peer stream."""
    import time

    svc = StatefulModelService(StatefulFakeModel(vocab_size=16), token_quantum=2)
    peer_tokens: list[int] = []
    disc_summary_box: list[Any] = []
    barrier = threading.Barrier(2)

    with svc:
        svc.create_session(session_id="disc")
        svc.create_session(session_id="peer")

        def _disc_client() -> None:
            req = svc.validate_stream_request(
                "disc", {"token_ids": [1, 2], "max_new_tokens": 12, "temperature": 0.0}
            )
            barrier.wait(timeout=5.0)
            seen = 0

            def _on_tok(_ev: dict[str, Any]) -> bool:
                nonlocal seen
                seen += 1
                return seen < 2  # disconnect after 2 tokens (1 quantum)

            disc_summary_box.append(svc.stream_session("disc", req, on_token=_on_tok))

        def _peer_client() -> None:
            req = svc.validate_stream_request(
                "peer", {"token_ids": [3, 4], "max_new_tokens": 8, "temperature": 0.0}
            )
            barrier.wait(timeout=5.0)

            def _on_tok(ev: dict[str, Any]) -> bool:
                peer_tokens.append(ev["token_id"])
                time.sleep(0.002)
                return True

            summary = svc.stream_session("peer", req, on_token=_on_tok)
            assert summary.finish_reason == "length"

        t1 = threading.Thread(target=_disc_client)
        t2 = threading.Thread(target=_peer_client)
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)

    assert len(disc_summary_box) == 1
    assert disc_summary_box[0].finish_reason == "client_disconnect"
    assert disc_summary_box[0].generated_tokens == 2
    assert len(peer_tokens) == 8


def test_kv_aware_model_info_and_eviction_metadata_cleanup():
    """GET /v1/model/info reports KV-aware memory telemetry and drops evicted session metadata."""
    cfg = MambaConfig(
        d_model=64,
        n_layers=2,
        head_dim=16,
        attn_layers=[1],
        n_attn_heads=4,
        n_kv_heads=2,
        vocab_size=16,
        seq_len=64,
    )
    fixed = per_session_state_bytes(cfg)
    kv_per_tok = kv_cache_memory_bytes(cfg, 1, precision="fp32")
    budget = 2 * fixed + 4 * kv_per_tok

    model = StatefulFakeModel(vocab_size=16, config=cfg)
    svc = StatefulModelService(model, memory_budget_bytes=budget, token_quantum=3)

    with _RunningServer(svc) as srv:
        status, _, info0 = _json_request(srv.base_url, "GET", "/v1/model/info")
        assert status == 200
        assert info0["kv_cache_bytes_per_token"] == kv_per_tok
        assert info0["active_memory_bytes"] == 0
        assert info0["memory_budget_bytes"] == budget
        assert info0["token_quantum"] == 3

        _json_request(srv.base_url, "POST", "/v1/sessions", {"session_id": "s1"})
        _json_request(srv.base_url, "POST", "/v1/sessions", {"session_id": "s2"})
        status, _, info1 = _json_request(srv.base_url, "GET", "/v1/model/info")
        assert info1["active_memory_bytes"] == 2 * fixed

        # Stream 3 prompt + 3 generated = 6 tokens on s2 -> total 2*fixed + 6*kv_per_tok > budget
        # -> evicts LRU s1 and cleans up s1 metadata.
        status, _, ev = _sse_request(
            srv.base_url,
            "/v1/sessions/s2/stream",
            {"token_ids": [1, 2, 3], "max_new_tokens": 3, "temperature": 0.0},
        )
        assert status == 200
        assert [d for e, d in ev if e == "done"][0]["generated_tokens"] == 3

        status, _, info2 = _json_request(srv.base_url, "GET", "/v1/model/info")
        assert info2["active_sessions"] == 1
        assert info2["active_memory_bytes"] == fixed + 6 * kv_per_tok

        # Evicted session s1 returns 404 cleanly.
        status, _, err = _json_request(srv.base_url, "DELETE", "/v1/sessions/s1")
        assert status == 404
        assert err["error"]["code"] == "session_not_found"


def test_cli_token_quantum_arg_parsing(tmp_path):
    cfg_path = tmp_path / "toy.yaml"
    cfg_path.write_text("d_model: 32\nn_layers: 2\n", encoding="utf-8")
    parser = build_arg_parser()
    assert parser.parse_args(["--config", str(cfg_path)]).token_quantum == 6
    assert parser.parse_args(["--config", str(cfg_path), "--token-quantum", "4"]).token_quantum == 4
    for bad in ("0", "-2"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--config", str(cfg_path), "--token-quantum", bad])


def _assert_real_backend_concurrent_streaming_parity(backend_name: str) -> None:
    from src.model.backend import get_backend

    backend = get_backend(backend_name)
    backend.seed(123)
    cfg = _tiny_real_config()
    model = backend.model_cls(cfg)

    prompts = {
        "r0": ([1, 2, 3], [4, 5]),
        "r1": ([6, 7, 8], [9, 10]),
    }

    # Isolated single-client reference
    ref: dict[str, tuple[list[int], list[int]]] = {}
    with StatefulModelService(
        model, to_numpy=backend.to_numpy, backend_name=backend.name, token_quantum=2
    ) as ref_svc:
        for sid, (p1, p2) in prompts.items():
            ref_svc.create_session(session_id=sid)
            r1 = ref_svc.stream_session(
                sid,
                ref_svc.validate_stream_request(
                    sid, {"token_ids": p1, "max_new_tokens": 6, "temperature": 0.0}
                ),
            )
            r2 = ref_svc.stream_session(
                sid,
                ref_svc.validate_stream_request(
                    sid, {"token_ids": p2, "max_new_tokens": 6, "temperature": 0.0}
                ),
            )
            assert r1.prefill_used is True and r2.prefill_used is True
            ref[sid] = (r1.token_ids, r2.token_ids)

    # Concurrent multi-client run over live HTTP/SSE
    svc = StatefulModelService(
        model, to_numpy=backend.to_numpy, backend_name=backend.name, token_quantum=2
    )
    out: dict[str, tuple[list[int], list[int]]] = {}
    errors: list[Exception] = []
    barrier = threading.Barrier(len(prompts))

    with _RunningServer(svc) as srv:
        for sid in prompts:
            status, _, _ = _json_request(srv.base_url, "POST", "/v1/sessions", {"session_id": sid})
            assert status == 201

        def _run_client(sid: str, p1: list[int], p2: list[int]) -> None:
            try:
                barrier.wait(timeout=5.0)
                st1, _, ev1 = _sse_request(
                    srv.base_url,
                    f"/v1/sessions/{sid}/stream",
                    {"token_ids": p1, "max_new_tokens": 6, "temperature": 0.0},
                )
                assert st1 == 200
                st2, _, ev2 = _sse_request(
                    srv.base_url,
                    f"/v1/sessions/{sid}/stream",
                    {"token_ids": p2, "max_new_tokens": 6, "temperature": 0.0},
                )
                assert st2 == 200
                assert [d for e, d in ev2 if e == "done"][0]["prefill_used"] is True
                out[sid] = (
                    [d["token_id"] for e, d in ev1 if e == "token"],
                    [d["token_id"] for e, d in ev2 if e == "token"],
                )
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [
            threading.Thread(target=_run_client, args=(sid, p1, p2))
            for sid, (p1, p2) in prompts.items()
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20.0)

    assert not errors
    assert out == ref


@pytest.mark.skipif(not _HAVE_MLX, reason="mlx unavailable")
def test_backend_mlx_concurrent_interleaved_streaming_parity():
    _assert_real_backend_concurrent_streaming_parity("mlx")


@pytest.mark.skipif(not _HAVE_TORCH, reason="torch unavailable")
def test_backend_cuda_concurrent_interleaved_streaming_parity():
    _assert_real_backend_concurrent_streaming_parity("cuda")


def test_active_streaming_sessions_pinned_and_no_lock_leak():
    """Active streaming sessions are pinned against mid-stream eviction; unknown IDs don't leak locks (#555)."""
    cfg = MambaConfig(
        d_model=64,
        n_layers=2,
        head_dim=16,
        attn_layers=[1],
        n_attn_heads=4,
        n_kv_heads=2,
        vocab_size=16,
    )
    fixed = per_session_state_bytes(cfg)
    kv_per_tok = kv_cache_memory_bytes(cfg, 1, precision="fp32")
    # Budget holds 3 fresh sessions + 12 KV tokens: one stream alone (3+8=11 tokens) fits,
    # while two concurrent active streams (22 tokens combined) exceed budget and must evict
    # the newer idle session `s_idle`, never each other.
    budget = 3 * fixed + 12 * kv_per_tok
    svc = StatefulModelService(
        StatefulFakeModel(vocab_size=16, config=cfg),
        memory_budget_bytes=budget,
        token_quantum=1,
    )
    with _RunningServer(svc) as srv:
        # Unknown session IDs must return 404 without leaking entries in _session_locks.
        for method, path, body in (
            ("DELETE", "/v1/sessions/ghost-1", None),
            ("POST", "/v1/sessions/ghost-2/snapshot", {}),
            ("POST", "/v1/sessions/ghost-3/rewind", {"turns": 1}),
        ):
            st, _, _ = _json_request(srv.base_url, method, path, body)
            assert st == 404
        assert not any(k.startswith("ghost-") for k in svc._session_locks)

        for sid in ("s1", "s2", "s_idle"):
            st, _, _ = _json_request(srv.base_url, "POST", "/v1/sessions", {"session_id": sid})
            assert st == 201

        barrier = threading.Barrier(2)
        results: dict[str, list[tuple[str, dict]]] = {}
        errors: list[Exception] = []

        def _stream(sid: str, prompt: list[int]) -> None:
            try:
                barrier.wait(timeout=5.0)
                st, _, evs = _sse_request(
                    srv.base_url,
                    f"/v1/sessions/{sid}/stream",
                    {"token_ids": prompt, "max_new_tokens": 8, "temperature": 0.0},
                )
                assert st == 200
                results[sid] = evs
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        t1 = threading.Thread(target=_stream, args=("s1", [1, 2, 3]))
        t2 = threading.Thread(target=_stream, args=("s2", [4, 5, 6]))
        t1.start()
        t2.start()
        t1.join(timeout=15.0)
        t2.join(timeout=15.0)

        assert not errors
        for sid in ("s1", "s2"):
            assert [e for e, _ in results[sid] if e == "error"] == []
            assert len([e for e, _ in results[sid] if e == "token"]) == 8
            assert len([e for e, _ in results[sid] if e == "done"]) == 1
        assert "s_idle" not in svc.store
        assert "s1" in svc.store and "s2" in svc.store
        assert not svc.store.is_pinned("s1") and not svc.store.is_pinned("s2")


def test_same_session_concurrent_requests_serialize_cleanly():
    """Concurrent stream + snapshot on the same session_id serialize without state corruption (#555)."""
    svc = StatefulModelService(StatefulFakeModel(vocab_size=16), token_quantum=2)
    with _RunningServer(svc) as srv:
        st, _, _ = _json_request(srv.base_url, "POST", "/v1/sessions", {"session_id": "shared"})
        assert st == 201

        stream_out: dict[str, list[int]] = {}
        snap_out: dict[str, int] = {}
        errors: list[Exception] = []
        started = threading.Event()

        def _run_stream(name: str, prompt: list[int]) -> None:
            try:
                started.set()
                code, _, evs = _sse_request(
                    srv.base_url,
                    "/v1/sessions/shared/stream",
                    {"token_ids": prompt, "max_new_tokens": 6, "temperature": 0.0},
                )
                assert code == 200
                assert [e for e, _ in evs if e == "error"] == []
                stream_out[name] = [d["token_id"] for e, d in evs if e == "token"]
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        def _run_snapshot() -> None:
            try:
                started.wait(timeout=5.0)
                code, _, body = _json_request(srv.base_url, "POST", "/v1/sessions/shared/snapshot", {})
                assert code == 200
                snap_out["snapshot_id"] = body["snapshot_id"]
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        t1 = threading.Thread(target=_run_stream, args=("a", [1, 2]))
        t2 = threading.Thread(target=_run_stream, args=("b", [3, 4]))
        t3 = threading.Thread(target=_run_snapshot)
        t1.start()
        t2.start()
        t3.start()
        t1.join(timeout=15.0)
        t2.join(timeout=15.0)
        t3.join(timeout=15.0)

        assert not errors
        assert len(stream_out["a"]) == 6 and len(stream_out["b"]) == 6
        assert "snapshot_id" in snap_out
        # Total consumed tokens = 2 + 6 + 2 + 6 = 16; session state must remain intact.
        assert svc.store.session_position("shared") == 16


def test_session_guard_rejects_aba_lock_replacement():
    """Waiting caller whose session is deleted and recreated under the same ID gets 404 without touching the new session."""
    with StatefulModelService(StatefulFakeModel(vocab_size=16), token_quantum=2) as svc:
        svc.create_session(session_id="aba")
        assert "aba" in svc._session_locks
        old_lock = svc._session_locks["aba"]

        lock_fetched = threading.Event()
        orig_get = svc._get_session_lock

        def _signaling_get(sid: str) -> threading.Lock:
            lock = orig_get(sid)
            lock_fetched.set()
            return lock

        svc._get_session_lock = _signaling_get  # type: ignore[method-assign]
        captured: list[Exception] = []

        def _waiter() -> None:
            try:
                svc.snapshot_session("aba")
            except Exception as exc:
                captured.append(exc)

        old_lock.acquire()
        try:
            t = threading.Thread(target=_waiter)
            t.start()
            assert lock_fetched.wait(timeout=5.0)
            # Simulate delete + recreate of the same session_id while `_waiter` blocks on `old_lock`.
            with svc._lock:
                svc.store.remove("aba")
                svc._drop_session_metadata("aba")
            svc.create_session(session_id="aba")
            new_lock = svc._session_locks["aba"]
            assert new_lock is not old_lock
        finally:
            old_lock.release()

        t.join(timeout=5.0)
        assert not t.is_alive()
        assert not old_lock.locked()
        assert len(captured) == 1
        err = captured[0]
        assert isinstance(err, ServerError)
        assert err.status == 404
        assert err.code == "session_not_found"
        # Newly created session must remain untouched with zero snapshots.
        assert svc._histories["aba"] is not None
        assert svc._histories["aba"].depth() == 0

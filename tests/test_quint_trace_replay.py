"""Quint ITF trace-replay verification against `src/serve/server.py` (#485).

Replays authentic Quint ITF (Informal Trace Format) traces generated from
`harness/specs/stateful_serving.qnt` against both:
  1. `StatefulModelService` directly (verifying all 6 mutable NumPy state slots,
     retained snapshot buffer immutability, LRU session/tree eviction, child
     reparenting, `prefill_used`, and error codes at every step), and
  2. Live loopback HTTP/SSE (`create_server`), verifying wire status codes,
     JSON error envelopes, SSE `done` frames, and end-to-end non-aliasing.

Strictly portable above the hardware seam: zero imports of `mlx`, `torch`,
`bitsandbytes`, or `src.lsp`.
"""

from __future__ import annotations

import http.client
import json
import os
import shutil
import subprocess
import threading
import urllib.parse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.serve.server import (
    ServerError,
    StatefulModelService,
    StreamRequest,
    create_server,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "harness" / "specs" / "stateful_serving.qnt"
TRACES_DIR = REPO_ROOT / "harness" / "specs" / "traces"

CHECKED_IN_TRACES = [
    "linear_snapshot_rewind.itf.json",
    "branching_and_eviction.itf.json",
    "multi_session_lru_and_errors.itf.json",
]

# Matches `MAX_CONCURRENT = 2` in `harness/specs/stateful_serving.qnt`.
SPEC_MAX_CONCURRENT = 2
_MAX_TRACE_TOKENS = 64
EXPECTED_STATE_SLOTS = frozenset(
    {
        "ssm_state",
        "kv_cache",
        "engram_token_history",
        "engram_conv_state",
        "gdn_prev_v",
        "gdn_pos_offset",
    }
)


# ── ITF JSON decoder ──────────────────────────────────────────────────────────


def decode_itf_value(value: Any) -> Any:
    """Decode a Quint/Apalache ITF JSON value into native Python objects."""
    if isinstance(value, dict):
        if "#bigint" in value:
            return int(value["#bigint"])
        if "#map" in value:
            return {
                decode_itf_value(k): decode_itf_value(v)
                for k, v in value["#map"]
            }
        if "#set" in value:
            return {decode_itf_value(v) for v in value["#set"]}
        if "#tup" in value:
            return tuple(decode_itf_value(v) for v in value["#tup"])
        return {k: decode_itf_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_itf_value(v) for v in value]
    return value


def load_itf_trace(path: Path) -> list[dict[str, Any]]:
    """Load and validate an ITF JSON trace file, returning decoded state dicts."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), f"{path}: ITF root must be a JSON object"
    meta = raw.get("#meta")
    assert isinstance(meta, dict) and meta.get("format") == "ITF", (
        f"{path}: missing or invalid ITF #meta header: {meta!r}"
    )
    states = raw.get("states")
    assert isinstance(states, list) and len(states) >= 2, (
        f"{path}: ITF trace must contain at least 2 states"
    )
    return [decode_itf_value(st) for st in states]


# ── Multi-slot in-place-mutating fake ModelInterface ──────────────────────────


class InPlaceMultiSlotFakeModel:
    """Portable ModelInterface test double with 6 in-place-mutated NumPy buffers.

    Mirrors the exact state-slot taxonomy of `harness/specs/stateful_serving.qnt`:
      * `ssm_state`
      * `kv_cache`
      * `engram_token_history`
      * `engram_conv_state`
      * `gdn_prev_v`
      * `gdn_pos_offset`

    Crucially, `step()` mutates all 6 NumPy arrays IN PLACE before returning the
    state dict. If `SessionStore.get_state` or `SessionStore.set_state` ever
    omitted `clone_state()`, or if `clone_state()` performed a shallow copy, any
    subsequent `step()` would silently corrupt retained `RewindTree` snapshots.
    """

    def __init__(self, vocab_size: int = 16, seq_len: int = 128) -> None:
        self.config = SimpleNamespace(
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
        self.step_calls = 0
        self.clone_calls = 0

    def init_state(self, batch_size: int) -> dict[str, np.ndarray]:
        assert batch_size == 1
        return {
            "ssm_state": np.zeros((1,), dtype=np.int64),
            "kv_cache": np.zeros((_MAX_TRACE_TOKENS,), dtype=np.int64),
            "engram_token_history": np.zeros((_MAX_TRACE_TOKENS,), dtype=np.int64),
            "engram_conv_state": np.zeros((1,), dtype=np.int64),
            "gdn_prev_v": np.zeros((1,), dtype=np.int64),
            "gdn_pos_offset": np.zeros((1,), dtype=np.int64),
        }

    def _mutate_in_place(self, state: dict[str, np.ndarray], tok: int) -> None:
        """Apply `advanceState(st, tok)` from `stateful_serving.qnt` IN PLACE."""
        pos = int(state["gdn_pos_offset"][0])
        assert pos < _MAX_TRACE_TOKENS, f"trace exceeded {_MAX_TRACE_TOKENS} tokens"
        state["ssm_state"][0] = int(state["ssm_state"][0]) * 3 + tok + 1
        state["kv_cache"][pos] = tok * 10 + pos
        state["engram_token_history"][pos] = tok
        state["engram_conv_state"][0] = int(state["engram_conv_state"][0]) * 2 + tok
        state["gdn_prev_v"][0] = tok * 5 + pos
        state["gdn_pos_offset"][0] = pos + 1

    def _logits_from_state(self, state: dict[str, np.ndarray], tok: int) -> np.ndarray:
        vocab = self.config.vocab_size
        logits = np.zeros((1, vocab), dtype=np.float32)
        ssm = int(state["ssm_state"][0])
        conv = int(state["engram_conv_state"][0])
        pos = int(state["gdn_pos_offset"][0])
        peak = (ssm * 3 + conv * 5 + pos * 7 + tok + 1) % vocab
        logits[0, peak] = 10.0
        return logits

    def step(
        self,
        token: Any,
        state: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        self.step_calls += 1
        tok = int(np.asarray(token, dtype=np.int64).reshape(-1)[0])
        self._mutate_in_place(state, tok)
        return self._logits_from_state(state, tok), state

    def prefill(
        self,
        token_batch: Any,
        seg_ids: Any = None,
        *,
        last_only: bool = False,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        assert seg_ids is None
        self.prefill_calls += 1
        tokens = np.asarray(token_batch, dtype=np.int64)
        assert tokens.shape[0] == 1
        state = self.init_state(1)
        rows = []
        for t in range(tokens.shape[1]):
            tok = int(tokens[0, t])
            self._mutate_in_place(state, tok)
            rows.append(self._logits_from_state(state, tok))
        return (rows[-1] if last_only else np.stack(rows, axis=1)), state

    def clone_state(self, state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        self.clone_calls += 1
        return {k: np.array(v, copy=True) for k, v in state.items()}


class BrokenShallowCloneModel(InPlaceMultiSlotFakeModel):
    """Intentionally broken model whose `clone_state` aliases underlying NumPy arrays."""

    def clone_state(self, state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        self.clone_calls += 1
        return dict(state)


class SingleSlotAliasedCloneModel(InPlaceMultiSlotFakeModel):
    """Deep-copies 5 slots but shallow-aliases ONE named slot."""

    def __init__(self, aliased_slot: str) -> None:
        super().__init__()
        assert aliased_slot in EXPECTED_STATE_SLOTS
        self._aliased_slot = aliased_slot

    def clone_state(self, state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        self.clone_calls += 1
        return {
            k: (v if k == self._aliased_slot else np.array(v, copy=True))
            for k, v in state.items()
        }


class SingleSlotCorruptingCloneModel(InPlaceMultiSlotFakeModel):
    """Deep-copies all 6 slots (no pointer aliasing) but corrupts ONE slot's value."""

    def __init__(self, corrupted_slot: str) -> None:
        super().__init__()
        assert corrupted_slot in EXPECTED_STATE_SLOTS
        self._corrupted_slot = corrupted_slot

    def clone_state(self, state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        cloned = super().clone_state(state)
        arr = cloned[self._corrupted_slot]
        arr[0] = int(arr[0]) + 1
        return cloned


def _extract_model_state(state: dict[str, np.ndarray]) -> dict[str, Any]:
    """Project a 6-slot NumPy state dict into the Quint `ModelState` schema."""
    assert set(state.keys()) == EXPECTED_STATE_SLOTS, (
        f"unexpected state slot keys: {sorted(state.keys())}"
    )
    pos = int(state["gdn_pos_offset"][0])
    return {
        "ssm_state": int(state["ssm_state"][0]),
        "kv_cache": [int(x) for x in state["kv_cache"][:pos]],
        "engram_token_history": [int(x) for x in state["engram_token_history"][:pos]],
        "engram_conv_state": int(state["engram_conv_state"][0]),
        "gdn_prev_v": int(state["gdn_prev_v"][0]),
        "gdn_pos_offset": pos,
    }


def _assert_service_matches_quint_state(
    service: StatefulModelService,
    qstate: dict[str, Any],
    *,
    step_idx: int,
) -> None:
    """Assert full structural & 6-slot state agreement between Python and Quint."""
    expected_lru = list(qstate["session_lru"])
    assert service.store.session_ids() == expected_lru, (
        f"step {step_idx}: session_lru mismatch: "
        f"got {service.store.session_ids()}, expected {expected_lru}"
    )

    qsessions: dict[str, dict[str, Any]] = qstate["sessions"]
    qslots: dict[int, dict[str, Any]] = qstate["slot_store"]
    assert set(service.store.session_ids()) == set(qsessions.keys())

    # Verify non-aliasing of NumPy buffer data pointers across all live & snapshot slots.
    seen_data_ptrs: dict[int, str] = {}

    for sid, qrec in qsessions.items():
        # 1. Live session state matches all 6 Quint slots.
        live_raw = service.store._states[sid]
        live_proj = _extract_model_state(live_raw)
        expected_live = qslots[qrec["live_slot"]]
        assert live_proj == expected_live, (
            f"step {step_idx}, session {sid}: live 6-slot state mismatch:\n"
            f"  got:      {live_proj}\n"
            f"  expected: {expected_live}"
        )

        # Record live buffer pointers to prove zero aliasing with any snapshot.
        for slot_name, arr in live_raw.items():
            ptr = arr.__array_interface__["data"][0]
            assert ptr not in seen_data_ptrs, (
                f"step {step_idx}: buffer aliasing detected on live {sid}.{slot_name} "
                f"with {seen_data_ptrs[ptr]}"
            )
            seen_data_ptrs[ptr] = f"live:{sid}.{slot_name}"

        # 2. Token history & freshness.
        assert service._session_tokens[sid] == list(qrec["tokens"]), (
            f"step {step_idx}, session {sid}: token history mismatch"
        )
        assert service._is_fresh[sid] == bool(qrec["is_fresh"]), (
            f"step {step_idx}, session {sid}: is_fresh mismatch"
        )

        # 3. RewindTree topology & snapshot immutability across all 6 slots.
        qtree = qrec["tree"]
        qnodes: dict[int, dict[str, Any]] = qtree["nodes"]
        history = service._histories[sid]
        if qrec["rewind_depth"] == 0:
            assert history is None
            assert qnodes == {}
        else:
            assert history is not None
            assert history.max_depth == qrec["rewind_depth"]
            assert sorted(history.retained_ids()) == sorted(qnodes.keys()), (
                f"step {step_idx}, session {sid}: retained snapshot IDs mismatch: "
                f"got {history.retained_ids()}, expected {sorted(qnodes.keys())}"
            )
            expected_cur = None if qtree["current_id"] == -1 else qtree["current_id"]
            assert history.current() == expected_cur, (
                f"step {step_idx}, session {sid}: current snapshot mismatch"
            )
            for nid, qnode in qnodes.items():
                expected_parent = None if qnode["parent_id"] == -1 else qnode["parent_id"]
                assert history.tree.parent(nid) == expected_parent, (
                    f"step {step_idx}, session {sid}, node {nid}: parent mismatch"
                )
                assert history.tree.children(nid) == list(qnode["children"]), (
                    f"step {step_idx}, session {sid}, node {nid}: children mismatch"
                )
                # Inspect retained snapshot's 6 NumPy buffers directly for non-aliasing
                # and exact value immutability.
                snap_raw = history.tree._nodes[nid].state
                snap_proj = _extract_model_state(snap_raw)
                expected_snap = qslots[qnode["snap_slot"]]
                assert snap_proj == expected_snap, (
                    f"step {step_idx}, session {sid}, snap {nid}: snapshot mutated!\n"
                    f"  got:      {snap_proj}\n"
                    f"  expected: {expected_snap}"
                )
                for slot_name, arr in snap_raw.items():
                    ptr = arr.__array_interface__["data"][0]
                    assert ptr not in seen_data_ptrs, (
                        f"step {step_idx}: buffer aliasing detected on snap {sid}#{nid}.{slot_name} "
                        f"with {seen_data_ptrs[ptr]}"
                    )
                    seen_data_ptrs[ptr] = f"snap:{sid}#{nid}.{slot_name}"


# ── Replay engines (direct StatefulModelService + loopback HTTP/SSE) ──────────


def replay_trace_on_service(
    states: list[dict[str, Any]],
    *,
    model: InPlaceMultiSlotFakeModel | None = None,
) -> None:
    """Replay every step of a decoded Quint ITF trace directly on `StatefulModelService`."""
    assert len(states) >= 2, "ITF trace must contain at least 1 transition step (2+ states)"
    assert states[0]["last_op"]["op"] == "init", (
        f"ITF trace state 0 must be 'init', got {states[0]['last_op']['op']!r}"
    )
    mdl = model or InPlaceMultiSlotFakeModel()
    with StatefulModelService(
        mdl,
        max_concurrent=SPEC_MAX_CONCURRENT,
        default_rewind_depth=3,
    ) as service:
        _assert_service_matches_quint_state(service, states[0], step_idx=0)

        for idx, qstate in enumerate(states[1:], start=1):
            op = qstate["last_op"]
            kind = op["op"]
            sid = op["session_id"]
            arg = int(op["arg_int"])
            expected_status = int(op["status"])
            expected_err = op["error_code"]

            if expected_status >= 400:
                with pytest.raises(ServerError) as exc_info:
                    _dispatch_service_op(service, kind, sid, arg)
                assert exc_info.value.status == expected_status, (
                    f"step {idx} ({kind}): status mismatch"
                )
                assert exc_info.value.code == expected_err, (
                    f"step {idx} ({kind}): error_code mismatch"
                )
            else:
                res = _dispatch_service_op(service, kind, sid, arg)
                if kind == "model_info":
                    assert res["active_sessions"] == len(qstate["sessions"])
                    assert res["max_concurrent"] == SPEC_MAX_CONCURRENT
                    assert res["lsp_masking"] is False
                elif kind == "create_session":
                    assert res["session_id"] == sid
                    assert res["rewind_depth"] == arg
                    assert res["evicted_session_ids"] == list(op["evicted_ids"])
                elif kind == "delete_session":
                    assert res == {"session_id": sid, "deleted": True}
                elif kind == "stream":
                    assert res.prefill_used is bool(op["prefill_used"])
                    assert res.prompt_tokens == 1
                    assert res.generated_tokens == 0
                elif kind in ("snapshot", "rewind_to", "rewind_turns"):
                    assert res["snapshot_id"] == int(op["landed_id"])
                    expected_retained = sorted(
                        qstate["sessions"][sid]["tree"]["nodes"].keys()
                    )
                    assert res["retained_snapshots"] == expected_retained

            _assert_service_matches_quint_state(service, qstate, step_idx=idx)


def _dispatch_service_op(
    service: StatefulModelService,
    kind: str,
    sid: str,
    arg: int,
) -> Any:
    if kind == "model_info":
        return service.model_info()
    if kind == "create_session":
        return service.create_session(session_id=sid, rewind_depth=arg)
    if kind == "delete_session":
        return service.delete_session(sid)
    if kind == "stream":
        req = StreamRequest(token_ids=[arg], max_new_tokens=0, temperature=0.0)
        return service.stream_session(sid, req)
    if kind == "snapshot":
        return service.snapshot_session(sid)
    if kind == "rewind_to":
        return service.rewind_session(sid, snapshot_id=arg)
    if kind == "rewind_turns":
        return service.rewind_session(sid, turns=arg)
    raise AssertionError(f"unknown Quint op: {kind!r}")


class _RunningServer:
    def __init__(self, service: StatefulModelService) -> None:
        self.service = service
        self.server = create_server(service, host="127.0.0.1", port=0)
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> _RunningServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5.0)
        self.service.close()


def _http_request(
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, str, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        headers: dict[str, str] = {}
        raw_body: bytes | None = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(raw_body))
        conn.request(method, path, body=raw_body, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, resp.getheader("Content-Type", ""), data
    finally:
        conn.close()


def _parse_sse_events(raw: bytes) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.decode("utf-8").split("\n\n"):
        block = block.strip()
        if not block:
            continue
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:"):].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def replay_trace_on_http_server(states: list[dict[str, Any]]) -> None:
    """Replay every step of a decoded Quint ITF trace over loopback HTTP/SSE."""
    assert len(states) >= 2, "ITF trace must contain at least 1 transition step (2+ states)"
    assert states[0]["last_op"]["op"] == "init", (
        f"ITF trace state 0 must be 'init', got {states[0]['last_op']['op']!r}"
    )
    service = StatefulModelService(
        InPlaceMultiSlotFakeModel(),
        max_concurrent=SPEC_MAX_CONCURRENT,
        default_rewind_depth=3,
    )
    with _RunningServer(service) as srv:
        port = srv.server.port
        _assert_service_matches_quint_state(service, states[0], step_idx=0)

        for idx, qstate in enumerate(states[1:], start=1):
            op = qstate["last_op"]
            kind = op["op"]
            sid = op["session_id"]
            quoted_sid = urllib.parse.quote(sid, safe="")
            arg = int(op["arg_int"])
            expected_status = int(op["status"])
            expected_err = op["error_code"]

            if kind == "model_info":
                status, _, raw = _http_request(port, "GET", "/v1/model/info")
            elif kind == "create_session":
                status, _, raw = _http_request(
                    port,
                    "POST",
                    "/v1/sessions",
                    {"session_id": sid, "rewind_depth": arg},
                )
            elif kind == "delete_session":
                status, _, raw = _http_request(port, "DELETE", f"/v1/sessions/{quoted_sid}")
            elif kind == "stream":
                status, _, raw = _http_request(
                    port,
                    "POST",
                    f"/v1/sessions/{quoted_sid}/stream",
                    {"token_ids": [arg], "max_new_tokens": 0, "temperature": 0.0},
                )
            elif kind == "snapshot":
                status, _, raw = _http_request(
                    port, "POST", f"/v1/sessions/{quoted_sid}/snapshot", {}
                )
            elif kind == "rewind_to":
                status, _, raw = _http_request(
                    port,
                    "POST",
                    f"/v1/sessions/{quoted_sid}/rewind",
                    {"snapshot_id": arg},
                )
            elif kind == "rewind_turns":
                status, _, raw = _http_request(
                    port,
                    "POST",
                    f"/v1/sessions/{quoted_sid}/rewind",
                    {"turns": arg},
                )
            else:
                raise AssertionError(f"unknown Quint op: {kind!r}")

            assert status == expected_status, (
                f"HTTP step {idx} ({kind}): expected status {expected_status}, "
                f"got {status} ({raw!r})"
            )

            if expected_status >= 400:
                payload = json.loads(raw.decode("utf-8"))
                assert payload["error"]["code"] == expected_err
            elif kind == "stream":
                events = _parse_sse_events(raw)
                assert events[-1][0] == "done"
                assert events[-1][1]["prefill_used"] is bool(op["prefill_used"])
            else:
                payload = json.loads(raw.decode("utf-8"))
                if kind == "model_info":
                    assert payload["active_sessions"] == len(qstate["sessions"])
                    assert payload["lsp_masking"] is False
                elif kind == "create_session":
                    assert payload["evicted_session_ids"] == list(op["evicted_ids"])
                elif kind in ("snapshot", "rewind_to", "rewind_turns"):
                    assert payload["snapshot_id"] == int(op["landed_id"])

            _assert_service_matches_quint_state(service, qstate, step_idx=idx)


# ── Pytest suite ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("trace_name", CHECKED_IN_TRACES)
def test_checked_in_quint_itf_trace_replays_on_service_and_http(trace_name: str) -> None:
    """Every checked-in Quint ITF trace replays identically on service + loopback HTTP/SSE."""
    trace_path = TRACES_DIR / trace_name
    assert trace_path.is_file(), f"missing checked-in Quint ITF fixture: {trace_path}"
    states = load_itf_trace(trace_path)
    replay_trace_on_service(states)
    replay_trace_on_http_server(states)


def test_post_rewind_deterministic_continuation_identity() -> None:
    """Rewinding across a divergent branch produces bit-identical greedy continuations."""
    with StatefulModelService(
        InPlaceMultiSlotFakeModel(),
        max_concurrent=SPEC_MAX_CONCURRENT,
        default_rewind_depth=3,
    ) as service:
        service.create_session(session_id="s1", rewind_depth=3)
        service.stream_session("s1", StreamRequest(token_ids=[1], max_new_tokens=0))
        snap0 = service.snapshot_session("s1")["snapshot_id"]

        # Branch A: capture reference continuation from snap0.
        branch_a = service.stream_session(
            "s1", StreamRequest(token_ids=[2], max_new_tokens=6, temperature=0.0)
        )
        assert branch_a.prefill_used is False

        # Rewind to snap0 and diverge on Branch B (mutating all 6 live buffers in place).
        service.rewind_session("s1", snapshot_id=snap0)
        branch_b = service.stream_session(
            "s1", StreamRequest(token_ids=[3], max_new_tokens=6, temperature=0.0)
        )
        assert branch_b.token_ids != branch_a.token_ids

        # Rewind to snap0 again and replay Branch A: must be bit-identical.
        service.rewind_session("s1", snapshot_id=snap0)
        branch_a_replay = service.stream_session(
            "s1", StreamRequest(token_ids=[2], max_new_tokens=6, temperature=0.0)
        )
        assert branch_a_replay.token_ids == branch_a.token_ids


def test_broken_shallow_clone_model_fails_aliasing_replay() -> None:
    """Anti-vacuity guard: a shallow-copying model MUST fail the Quint aliasing replay."""
    states = load_itf_trace(TRACES_DIR / "linear_snapshot_rewind.itf.json")
    with pytest.raises(AssertionError, match="aliasing|mutated"):
        replay_trace_on_service(states, model=BrokenShallowCloneModel())


@pytest.mark.parametrize("slot_name", sorted(EXPECTED_STATE_SLOTS))
def test_single_slot_aliasing_or_mutation_caught_for_every_slot(slot_name: str) -> None:
    """Anti-vacuity: aliasing OR mutating ANY SINGLE one of the 6 slots MUST fail replay."""
    states = load_itf_trace(TRACES_DIR / "linear_snapshot_rewind.itf.json")
    with pytest.raises(AssertionError, match=f"aliasing.*{slot_name}|mutated"):
        replay_trace_on_service(states, model=SingleSlotAliasedCloneModel(slot_name))
    with pytest.raises(AssertionError, match="snapshot mutated|live 6-slot state mismatch"):
        replay_trace_on_service(states, model=SingleSlotCorruptingCloneModel(slot_name))


def test_replay_fails_loudly_on_empty_or_zero_step_trace(tmp_path: Path) -> None:
    """Anti-BLIND: 0-state and 1-state (0-step) ITF traces MUST fail loudly."""
    states = load_itf_trace(TRACES_DIR / "linear_snapshot_rewind.itf.json")
    for degenerate in ([], [states[0]]):
        with pytest.raises(AssertionError, match="at least 1 transition step"):
            replay_trace_on_service(degenerate)
        with pytest.raises(AssertionError, match="at least 1 transition step"):
            replay_trace_on_http_server(degenerate)

    zero_step_file = tmp_path / "zero_step.itf.json"
    zero_step_file.write_text(
        json.dumps({"#meta": {"format": "ITF"}, "states": [{"last_op": {"op": "init"}}]}),
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="at least 2 states"):
        load_itf_trace(zero_step_file)


def test_replay_fails_loudly_on_unknown_op() -> None:
    """Anti-BLIND: an unknown Quint `op` name MUST raise AssertionError (never silent skip)."""
    states = load_itf_trace(TRACES_DIR / "linear_snapshot_rewind.itf.json")
    bad_step = json.loads(json.dumps(states[1]))
    bad_step["last_op"]["op"] = "unknown_future_op"
    bad_trace = [states[0], bad_step]

    with pytest.raises(AssertionError, match="unknown Quint op"):
        replay_trace_on_service(bad_trace)
    with pytest.raises(AssertionError, match="unknown Quint op"):
        replay_trace_on_http_server(bad_trace)


def test_live_quint_generated_trace_replays_cleanly(tmp_path: Path) -> None:
    """Replay a live Quint-generated ITF trace (via GORGON_QUINT_LIVE_ITF or `quint` on PATH)."""
    env_trace = os.environ.get("GORGON_QUINT_LIVE_ITF")
    if env_trace:
        live_path = Path(env_trace)
        assert live_path.is_file(), f"GORGON_QUINT_LIVE_ITF does not exist: {live_path}"
    else:
        quint_bin = shutil.which("quint")
        if quint_bin is None:
            pytest.skip("`quint` not installed on PATH and GORGON_QUINT_LIVE_ITF not set")
        live_path = tmp_path / "live_trace.itf.json"
        proc = subprocess.run(
            [
                quint_bin,
                "run",
                "--max-samples=20",
                "--max-steps=20",
                "--invariant=allInvariants",
                f"--out-itf={live_path}",
                str(SPEC_PATH),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"quint run failed:\n{proc.stdout}\n{proc.stderr}"
        assert live_path.is_file()

    states = load_itf_trace(live_path)
    replay_trace_on_service(states)
    replay_trace_on_http_server(states)

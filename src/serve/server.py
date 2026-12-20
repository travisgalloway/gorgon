"""Stateful HTTP/SSE model server seam wrapping `ModelInterface` (portable).

Exposes Gorgon's persistent recurrent-state serving primitives (`SessionStore`,
`SessionHistory`, `RewindTree`, `generate`, `sample`) over a 5-endpoint HTTP/SSE
contract (`docs/design/20-cross-platform-harness.md` Section 4) using Python's
standard library (`http.server.ThreadingHTTPServer`) with zero third-party HTTP
dependencies:

  * `GET  /v1/model/info`             — capability & per-session state budget discovery
  * `POST /v1/sessions`               — allocate persistent SSM + hybrid KV session
  * `DELETE /v1/sessions/{id}`        — release a session and its rewind tree
  * `POST /v1/sessions/{id}/stream`   — consume delta tokens and stream SSE tokens
  * `POST /v1/sessions/{id}/snapshot` — capture an O(1) cloned turn-boundary snapshot
  * `POST /v1/sessions/{id}/rewind`   — restore a prior snapshot by ID or turn hops

Hard boundaries preserved:
  * Strictly above the `ModelInterface` hardware seam: NEVER imports `mlx`, `torch`,
    or `bitsandbytes` at module level (CLI lazily delegates to `src.model.backend`).
  * Zero live LSP logit masking: NEVER imports or invokes `src.lsp`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import queue
import socket
import socketserver
import stat
import sys
import threading
import urllib.parse
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from ..model.interface import ModelInterface
from . import sampling
from .generate import generate
from .sessions import SessionHistory, SessionStore, per_session_state_bytes

logger = logging.getLogger(__name__)

_MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB safety cap for JSON payloads
_MAX_CHUNK_LINE_BYTES = 65536
_MAX_CHUNK_TRAILER_BYTES = 65536
_MAX_CHUNK_TRAILER_LINES = 100
_DEFAULT_CLIENT_TIMEOUT_S = 30.0


class ServerError(Exception):
    """Structured HTTP error mapped to the server's JSON error envelope."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = int(status)
        self.code = code
        self.message = message

    def to_payload(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message}}


@dataclass(frozen=True)
class StreamRequest:
    """Validated parameters for a single `POST /v1/sessions/{id}/stream` call."""

    token_ids: list[int]
    max_new_tokens: int = 128
    temperature: float = 0.0
    top_k: int | None = None
    top_p: float | None = None
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int | None = None
    seed: int | None = None
    eos_ids: frozenset[int] = frozenset()


@dataclass(frozen=True)
class StreamSummary:
    """Completion metadata emitted in the terminal SSE `done` event."""

    session_id: str
    generated_tokens: int
    finish_reason: str
    prompt_tokens: int
    prefill_used: bool
    token_ids: list[int]

    def to_event_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "generated_tokens": self.generated_tokens,
            "finish_reason": self.finish_reason,
            "prompt_tokens": self.prompt_tokens,
            "prefill_used": self.prefill_used,
        }


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


class _ModelAffinityExecutor:
    """Dedicated single daemon thread so all ModelInterface calls share one OS thread.

    MLX Metal streams are thread-local: evaluating lazy graphs created on one
    `ThreadingHTTPServer` worker thread from a different worker thread raises
    `RuntimeError: There is no Stream(gpu, ...) in current thread`. Routing all
    model and state operations through one persistent worker thread guarantees
    thread affinity and deterministic serialization across concurrent requests.
    """

    def __init__(self) -> None:
        self._queue: queue.Queue[
            tuple[Callable[[], Any], threading.Event, list[tuple[bool, Any]]] | None
        ] = queue.Queue()
        self._closed = False
        self._state_lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run,
            name="gorgon-model-worker",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            fn, done, result_box = item
            try:
                result_box.append((True, fn()))
            except BaseException as exc:  # noqa: BLE001
                result_box.append((False, exc))
            finally:
                done.set()

    def run(self, fn: Callable[[], Any]) -> Any:
        if threading.current_thread() is self._thread:
            return fn()
        with self._state_lock:
            if self._closed:
                raise RuntimeError("StatefulModelService has been closed")
            done = threading.Event()
            result_box: list[tuple[bool, Any]] = []
            self._queue.put((fn, done, result_box))
        done.wait()
        ok, payload = result_box[0]
        if ok:
            return payload
        raise payload

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            self._queue.put(None)
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=5.0)


class StatefulModelService:
    """Thread-safe domain service owning `SessionStore`, `SessionHistory`, and model execution.

    Serializes model execution and state mutations onto a single dedicated worker thread
    (preserving MLX/CUDA thread-local stream affinity) guarded by an `RLock`.
    """

    def __init__(
        self,
        model: ModelInterface,
        *,
        to_numpy: Callable[[Any], np.ndarray] = np.asarray,
        backend_name: str = "portable",
        max_concurrent: int | None = None,
        memory_budget_bytes: int | None = None,
        default_rewind_depth: int = 32,
        max_ctx: int | None = None,
        tokenizer: Any | None = None,
        token_quantum: int = 6,
    ) -> None:
        if not _is_strict_int(default_rewind_depth) or default_rewind_depth < 0:
            raise ValueError(
                f"default_rewind_depth must be an int >= 0 (got {default_rewind_depth!r})"
            )
        if not _is_strict_int(token_quantum) or token_quantum < 1:
            raise ValueError(
                f"token_quantum must be an int >= 1 (got {token_quantum!r})"
            )
        resolved_max_ctx = (
            int(getattr(model.config, "seq_len", 4096))
            if max_ctx is None
            else max_ctx
        )
        if not _is_strict_int(resolved_max_ctx) or resolved_max_ctx < 1:
            raise ValueError(f"max_ctx must be an int >= 1 (got {resolved_max_ctx!r})")

        self.model = model
        self.to_numpy = to_numpy
        self.backend_name = backend_name
        self.default_rewind_depth = int(default_rewind_depth)
        self.max_ctx = int(resolved_max_ctx)
        self.tokenizer = tokenizer
        self.token_quantum = int(token_quantum)

        self.store = SessionStore(
            model,
            memory_budget_bytes=memory_budget_bytes,
            max_concurrent=max_concurrent,
        )
        self._lock = threading.RLock()
        self._executor = _ModelAffinityExecutor()
        self._session_locks: dict[str, threading.Lock] = {}
        self._histories: dict[str, SessionHistory | None] = {}
        self._rewind_depths: dict[str, int] = {}
        self._is_fresh: dict[str, bool] = {}
        self._session_tokens: dict[str, list[int]] = {}
        self._snapshot_tokens: dict[str, dict[int, list[int]]] = {}

    def close(self) -> None:
        """Stop the dedicated model worker thread."""
        self._executor.close()

    def __enter__(self) -> StatefulModelService:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # --- helpers --------------------------------------------------------------------

    def _encode_prompt(self, text: str) -> list[int]:
        if self.tokenizer is None:
            raise ServerError(
                400,
                "invalid_request",
                "prompt text requires a configured tokenizer; pass `token_ids` instead",
            )
        try:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            ids = self.tokenizer.encode(text)
        return [int(t) for t in ids]

    def _decode_token(self, token_id: int) -> str:
        if self.tokenizer is None:
            return ""
        return str(self.tokenizer.decode([token_id]))

    def _get_session_lock(self, session_id: str) -> threading.Lock:
        with self._lock:
            self._require_session(session_id)
            lock = self._session_locks.get(session_id)
            if lock is None:
                lock = threading.Lock()
                self._session_locks[session_id] = lock
            return lock

    @contextlib.contextmanager
    def _session_guard(self, session_id: str) -> Iterator[None]:
        lock = self._get_session_lock(session_id)
        lock.acquire()
        try:
            with self._lock:
                if self._session_locks.get(session_id) is not lock:
                    raise ServerError(
                        404,
                        "session_not_found",
                        f"session {session_id!r} does not exist",
                    )
            yield
        finally:
            lock.release()

    def _cleanup_evicted(self) -> None:
        """Drop service metadata for any sessions LRU-evicted by `SessionStore` (caller holds `self._lock`)."""
        for ev_id in self.store.last_evicted:
            self._drop_session_metadata(ev_id)

    def _drop_session_metadata(self, session_id: str) -> None:
        self._histories.pop(session_id, None)
        self._rewind_depths.pop(session_id, None)
        self._is_fresh.pop(session_id, None)
        self._session_tokens.pop(session_id, None)
        self._snapshot_tokens.pop(session_id, None)
        self._session_locks.pop(session_id, None)

    def _require_session(self, session_id: str) -> None:
        if session_id not in self.store:
            raise ServerError(
                404,
                "session_not_found",
                f"session {session_id!r} does not exist",
            )

    # --- endpoints ------------------------------------------------------------------

    def model_info(self) -> dict[str, Any]:
        """Return model capabilities, state budget metadata, and active session count."""
        with self._lock:
            return {
                "vocab_size": int(self.model.config.vocab_size),
                "max_ctx": self.max_ctx,
                "supports_rewind": self.default_rewind_depth >= 1,
                "backend": self.backend_name,
                "per_session_state_bytes": per_session_state_bytes(self.model.config),
                "kv_cache_bytes_per_token": self.store.kv_cache_bytes_per_token,
                "active_memory_bytes": self.store.total_memory_bytes(),
                "memory_budget_bytes": self.store.memory_budget_bytes,
                "token_quantum": self.token_quantum,
                "max_concurrent": self.store.max_concurrent,
                "active_sessions": len(self.store),
                "lsp_masking": False,
            }

    def create_session(
        self,
        *,
        session_id: str | None = None,
        rewind_depth: int | None = None,
    ) -> dict[str, Any]:
        """Allocate a persistent session slot in `SessionStore` and optional `SessionHistory`."""
        if session_id is None:
            sid = uuid.uuid4().hex
        else:
            if (
                not isinstance(session_id, str)
                or not session_id.strip()
                or "/" in session_id
            ):
                raise ServerError(
                    400,
                    "invalid_request",
                    "session_id must be a non-empty string without '/'",
                )
            sid = session_id

        depth = self.default_rewind_depth if rewind_depth is None else rewind_depth
        if not _is_strict_int(depth) or depth < 0:
            raise ServerError(
                400,
                "invalid_request",
                f"rewind_depth must be an integer >= 0 (got {depth!r})",
            )

        def _create() -> dict[str, Any]:
            with self._lock:
                if sid in self.store:
                    raise ServerError(
                        409,
                        "session_already_exists",
                        f"session {sid!r} already exists",
                    )
                evicted = self.store.create(sid)
                for ev_id in evicted:
                    self._drop_session_metadata(ev_id)

                self._histories[sid] = (
                    SessionHistory(self.store, sid, max_depth=depth)
                    if depth >= 1
                    else None
                )
                self._rewind_depths[sid] = depth
                self._is_fresh[sid] = True
                self._session_tokens[sid] = []
                self._snapshot_tokens[sid] = {}
                self._session_locks[sid] = threading.Lock()

                return {
                    "session_id": sid,
                    "supports_rewind": depth >= 1,
                    "rewind_depth": depth,
                    "evicted_session_ids": evicted,
                }

        return self._executor.run(_create)

    def delete_session(self, session_id: str) -> dict[str, Any]:
        """Release a session and discard its rewind tree."""

        def _delete() -> dict[str, Any]:
            with self._lock:
                self._require_session(session_id)
                self.store.remove(session_id)
                self._drop_session_metadata(session_id)
                return {"session_id": session_id, "deleted": True}

        with self._session_guard(session_id):
            return self._executor.run(_delete)

    def validate_stream_request(
        self,
        session_id: str,
        payload: dict[str, Any],
    ) -> StreamRequest:
        """Validate session existence and stream request parameters before starting SSE."""
        if not isinstance(payload, dict):
            raise ServerError(400, "invalid_request", "request body must be a JSON object")

        with self._lock:
            self._require_session(session_id)

        vocab_size = int(self.model.config.vocab_size)
        has_token_ids = "token_ids" in payload and payload["token_ids"] is not None
        has_prompt = "prompt" in payload and payload["prompt"] is not None
        if has_token_ids == has_prompt:
            raise ServerError(
                400,
                "invalid_request",
                "provide exactly one of `token_ids` or `prompt`",
            )

        if has_token_ids:
            raw_ids = payload["token_ids"]
            if not isinstance(raw_ids, list) or len(raw_ids) == 0:
                raise ServerError(
                    400,
                    "invalid_request",
                    "`token_ids` must be a non-empty list of integers",
                )
            token_ids: list[int] = []
            for idx, tid in enumerate(raw_ids):
                if not _is_strict_int(tid):
                    raise ServerError(
                        400,
                        "invalid_request",
                        f"`token_ids[{idx}]` must be an integer (got {tid!r})",
                    )
                if tid < 0 or tid >= vocab_size:
                    raise ServerError(
                        400,
                        "invalid_request",
                        f"`token_ids[{idx}]`={tid} is out of range [0, {vocab_size})",
                    )
                token_ids.append(int(tid))
        else:
            prompt = payload["prompt"]
            if not isinstance(prompt, str) or len(prompt) == 0:
                raise ServerError(
                    400,
                    "invalid_request",
                    "`prompt` must be a non-empty string",
                )
            token_ids = self._encode_prompt(prompt)
            if not token_ids:
                raise ServerError(
                    400,
                    "invalid_request",
                    "`prompt` encoded to an empty token sequence",
                )
            for idx, tid in enumerate(token_ids):
                if tid < 0 or tid >= vocab_size:
                    raise ServerError(
                        400,
                        "invalid_request",
                        f"encoded prompt token[{idx}]={tid} is out of range [0, {vocab_size})",
                    )

        max_new_tokens = payload.get("max_new_tokens", 128)
        if not _is_strict_int(max_new_tokens) or max_new_tokens < 0:
            raise ServerError(
                400,
                "invalid_request",
                f"`max_new_tokens` must be an integer >= 0 (got {max_new_tokens!r})",
            )

        temperature = payload.get("temperature", 0.0)
        if not _is_finite_number(temperature) or float(temperature) < 0.0:
            raise ServerError(
                400,
                "invalid_request",
                f"`temperature` must be a finite number >= 0.0 (got {temperature!r})",
            )

        top_k = payload.get("top_k")
        if top_k is not None and (not _is_strict_int(top_k) or top_k < 1):
            raise ServerError(
                400,
                "invalid_request",
                f"`top_k` must be an integer >= 1 (got {top_k!r})",
            )

        top_p = payload.get("top_p")
        if top_p is not None and (
            not _is_finite_number(top_p) or not (0.0 < float(top_p) <= 1.0)
        ):
            raise ServerError(
                400,
                "invalid_request",
                f"`top_p` must be in (0.0, 1.0] (got {top_p!r})",
            )

        repetition_penalty = payload.get("repetition_penalty", 1.0)
        if not _is_finite_number(repetition_penalty) or float(repetition_penalty) < 1.0:
            raise ServerError(
                400,
                "invalid_request",
                f"`repetition_penalty` must be a finite number >= 1.0 (got {repetition_penalty!r})",
            )

        no_repeat_ngram_size = payload.get("no_repeat_ngram_size")
        if no_repeat_ngram_size is not None and (
            not _is_strict_int(no_repeat_ngram_size) or no_repeat_ngram_size < 1
        ):
            raise ServerError(
                400,
                "invalid_request",
                f"`no_repeat_ngram_size` must be an integer >= 1 (got {no_repeat_ngram_size!r})",
            )

        seed = payload.get("seed")
        if seed is not None and (not _is_strict_int(seed) or seed < 0):
            raise ServerError(
                400,
                "invalid_request",
                f"`seed` must be an integer >= 0 (got {seed!r})",
            )

        raw_eos = payload.get("eos_ids")
        eos_set: set[int] = set()
        if raw_eos is not None:
            if not isinstance(raw_eos, list):
                raise ServerError(
                    400,
                    "invalid_request",
                    "`eos_ids` must be a list of integers",
                )
            for idx, eid in enumerate(raw_eos):
                if not _is_strict_int(eid) or eid < 0 or eid >= vocab_size:
                    raise ServerError(
                        400,
                        "invalid_request",
                        f"`eos_ids[{idx}]`={eid!r} must be an integer in [0, {vocab_size})",
                    )
                eos_set.add(int(eid))

        return StreamRequest(
            token_ids=token_ids,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_k=int(top_k) if top_k is not None else None,
            top_p=float(top_p) if top_p is not None else None,
            repetition_penalty=float(repetition_penalty),
            no_repeat_ngram_size=(
                int(no_repeat_ngram_size) if no_repeat_ngram_size is not None else None
            ),
            seed=int(seed) if seed is not None else None,
            eos_ids=frozenset(eos_set),
        )

    def stream_session(
        self,
        session_id: str,
        request: StreamRequest,
        *,
        on_token: Callable[[dict[str, Any]], bool | None] | None = None,
    ) -> StreamSummary:
        """Consume delta tokens and stream generated tokens in interleaved token quanta (#555).

        Executes prefill (or `prefill_with_state` on subsequent/rewound turns) and decode
        slices of at most `self.token_quantum` tokens on `_ModelAffinityExecutor`, yielding
        the worker thread between quanta so concurrent clients make interleaved progress
        without head-of-line blocking. `on_token(event_dict)` is invoked off the worker
        thread; returning `False` cleanly halts generation after the current slice.
        """
        with self._session_guard(session_id):
            with self._lock:
                self._require_session(session_id)
                self.store.pin(session_id)
            try:
                rng = np.random.default_rng(request.seed)
                generated: list[int] = []
                hit_eos = False
                disconnected = False

                # 1) Prefill / stateful suffix prefill slice on affinity worker thread.
                def _prefill_slice() -> tuple[np.ndarray, bool, list[int]]:
                    with self._lock:
                        self._require_session(session_id)
                        prior = list(self._session_tokens.get(session_id, ()))
                        logits = self.store.prefill(session_id, request.token_ids)
                        used_parallel = bool(self.store.last_prefill_used_parallel)
                        self._cleanup_evicted()
                        self._is_fresh[session_id] = False
                        self._session_tokens[session_id].extend(request.token_ids)
                        logits_row = np.array(self.to_numpy(logits)[0], copy=True)
                        return logits_row, used_parallel, prior + list(request.token_ids)

                last_logits, prefill_used, context_tokens = self._executor.run(_prefill_slice)

                # 2) Token-quantum decode loop: release worker thread & flush SSE between quanta.
                while (
                    len(generated) < request.max_new_tokens
                    and not hit_eos
                    and not disconnected
                ):
                    remaining = request.max_new_tokens - len(generated)
                    quantum_budget = min(self.token_quantum, remaining)

                    def _decode_quantum(
                        budget: int = quantum_budget,
                        cur_logits: np.ndarray = last_logits,
                    ) -> tuple[list[dict[str, Any]], np.ndarray, bool]:
                        with self._lock:
                            self._require_session(session_id)
                            slice_events: list[dict[str, Any]] = []
                            logits_row = cur_logits
                            eos_hit_here = False
                            for _ in range(budget):
                                tok = sampling.sample(
                                    logits_row,
                                    temperature=request.temperature,
                                    top_k=request.top_k,
                                    top_p=request.top_p,
                                    rng=rng,
                                    previous_tokens=context_tokens,
                                    repetition_penalty=request.repetition_penalty,
                                    no_repeat_ngram_size=request.no_repeat_ngram_size,
                                )
                                if request.eos_ids and tok in request.eos_ids:
                                    eos_hit_here = True
                                    break
                                next_logits = self.store.step(session_id, tok)
                                self._cleanup_evicted()
                                self._session_tokens[session_id].append(tok)
                                context_tokens.append(tok)
                                generated.append(tok)
                                slice_events.append(
                                    {
                                        "token_id": int(tok),
                                        "text": self._decode_token(int(tok)),
                                        "index": len(generated) - 1,
                                    }
                                )
                                logits_row = np.array(
                                    self.to_numpy(next_logits)[0], copy=True
                                )
                            return slice_events, logits_row, eos_hit_here

                    slice_events, last_logits, eos_hit_here = self._executor.run(
                        _decode_quantum
                    )
                    if eos_hit_here:
                        hit_eos = True
                    if on_token is not None:
                        for ev in slice_events:
                            keep_going = on_token(ev)
                            if keep_going is False:
                                disconnected = True
                                break

                if disconnected:
                    finish_reason = "client_disconnect"
                elif hit_eos:
                    finish_reason = "eos"
                else:
                    finish_reason = "length"

                return StreamSummary(
                    session_id=session_id,
                    generated_tokens=len(generated),
                    finish_reason=finish_reason,
                    prompt_tokens=len(request.token_ids),
                    prefill_used=prefill_used,
                    token_ids=list(generated),
                )
            finally:
                with self._lock:
                    self.store.unpin(session_id)

    def snapshot_session(self, session_id: str) -> dict[str, Any]:
        """Commit an O(1) cloned turn-boundary snapshot into the session's `RewindTree`."""

        def _snapshot() -> dict[str, Any]:
            with self._lock:
                self._require_session(session_id)
                history = self._histories.get(session_id)
                if history is None:
                    raise ServerError(
                        400,
                        "rewind_disabled",
                        f"rewind is disabled for session {session_id!r} (rewind_depth=0)",
                    )
                snapshot_id = history.commit_turn()
                retained_list = history.retained_ids()
                retained_set = set(retained_list)
                snap_map = self._snapshot_tokens[session_id]
                for stale_id in [sid for sid in snap_map if sid not in retained_set]:
                    del snap_map[stale_id]
                snap_map[snapshot_id] = list(self._session_tokens[session_id])
                return {
                    "session_id": session_id,
                    "snapshot_id": snapshot_id,
                    "depth": history.depth(),
                    "retained_snapshots": retained_list,
                }

        with self._session_guard(session_id):
            return self._executor.run(_snapshot)

    def rewind_session(
        self,
        session_id: str,
        *,
        snapshot_id: int | None = None,
        turns: int | None = None,
    ) -> dict[str, Any]:
        """Restore a prior snapshot by absolute `snapshot_id` or relative `turns` hops."""
        with self._lock:
            self._require_session(session_id)

        if (snapshot_id is None) == (turns is None):
            raise ServerError(
                400,
                "invalid_rewind",
                "provide exactly one of `snapshot_id` or `turns`",
            )
        if snapshot_id is not None and (not _is_strict_int(snapshot_id) or snapshot_id < 0):
            raise ServerError(
                400,
                "invalid_rewind",
                f"`snapshot_id` must be an integer >= 0 (got {snapshot_id!r})",
            )
        if turns is not None and (not _is_strict_int(turns) or turns < 1):
            raise ServerError(
                400,
                "invalid_rewind",
                f"`turns` must be an integer >= 1 (got {turns!r})",
            )

        def _rewind() -> dict[str, Any]:
            with self._lock:
                self._require_session(session_id)
                history = self._histories.get(session_id)
                if history is None:
                    raise ServerError(
                        400,
                        "rewind_disabled",
                        f"rewind is disabled for session {session_id!r} (rewind_depth=0)",
                    )

                if snapshot_id is not None:
                    try:
                        landed = history.rewind_to(int(snapshot_id))
                    except LookupError as exc:
                        raise ServerError(404, "snapshot_not_found", str(exc)) from None
                else:
                    try:
                        landed = history.rewind_turns(int(turns))
                    except ValueError as exc:
                        raise ServerError(400, "invalid_rewind", str(exc)) from None

                self._cleanup_evicted()
                self._is_fresh[session_id] = False
                restored_tokens = self._snapshot_tokens[session_id].get(landed, [])
                self._session_tokens[session_id] = list(restored_tokens)
                return {
                    "session_id": session_id,
                    "snapshot_id": landed,
                    "depth": history.depth(),
                    "retained_snapshots": history.retained_ids(),
                }

        with self._session_guard(session_id):
            return self._executor.run(_rewind)


# --- HTTP / SSE transport -----------------------------------------------------------


def _format_sse_frame(event: str, payload: dict[str, Any]) -> bytes:
    data = json.dumps(payload, separators=(",", ":"))
    return f"event: {event}\ndata: {data}\n\n".encode("utf-8")


class _StatefulRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = _DEFAULT_CLIENT_TIMEOUT_S

    def setup(self) -> None:
        server_timeout = getattr(self.server, "request_timeout", None)
        if server_timeout is not None:
            self.timeout = server_timeout
        super().setup()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.debug("%s - " + format, self.address_string(), *args)

    def address_string(self) -> str:
        addr = self.client_address
        if isinstance(addr, tuple) and addr:
            return str(addr[0])
        return str(addr) if addr else "unix"

    @property
    def _service(self) -> StatefulModelService:
        return self.server.service  # type: ignore[attr-defined]

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        if extra_headers:
            for key, val in extra_headers.items():
                self.send_header(key, val)
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()
        self.close_connection = True

    def send_error(
        self,
        code: int,
        message: str | None = None,
        explain: str | None = None,
    ) -> None:
        """Emit structured JSON error envelopes instead of default HTML error pages."""
        msg = message or HTTPStatus(code).phrase
        payload = ServerError(int(code), "http_error", msg).to_payload()
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(code, msg)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
            self.wfile.flush()
        self.close_connection = True

    def _read_chunked_body(self) -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            size_line = self.rfile.readline(_MAX_CHUNK_LINE_BYTES)
            if not size_line:
                raise ServerError(400, "invalid_request", "truncated chunked request body")
            if not size_line.endswith(b"\n"):
                raise ServerError(400, "invalid_request", "chunk size line too long or truncated")
            size_token = size_line.split(b";", 1)[0].strip()
            try:
                chunk_size = int(size_token, 16)
            except ValueError:
                raise ServerError(400, "invalid_request", "invalid chunk size header") from None
            if chunk_size < 0:
                raise ServerError(400, "invalid_request", "invalid negative chunk size")
            if chunk_size == 0:
                # Consume optional trailer headers until terminating CRLF (bounded).
                trailer_bytes = 0
                trailer_lines = 0
                while True:
                    trailer = self.rfile.readline(_MAX_CHUNK_LINE_BYTES)
                    if not trailer:
                        raise ServerError(400, "invalid_request", "truncated chunked trailer")
                    if not trailer.endswith(b"\n"):
                        raise ServerError(
                            400, "invalid_request", "chunked trailer line too long or truncated"
                        )
                    if trailer in (b"\r\n", b"\n"):
                        break
                    trailer_lines += 1
                    trailer_bytes += len(trailer)
                    if (
                        trailer_lines > _MAX_CHUNK_TRAILER_LINES
                        or trailer_bytes > _MAX_CHUNK_TRAILER_BYTES
                    ):
                        raise ServerError(
                            400, "invalid_request", "chunked trailer exceeds allowed limit"
                        )
                break
            total += chunk_size
            if total > _MAX_REQUEST_BODY_BYTES:
                raise ServerError(
                    400,
                    "invalid_request",
                    f"chunked body exceeds allowed limit {_MAX_REQUEST_BODY_BYTES}",
                )
            data = self.rfile.read(chunk_size)
            if len(data) != chunk_size:
                raise ServerError(400, "invalid_request", "truncated chunk payload")
            crlf = self.rfile.read(2)
            if crlf != b"\r\n":
                raise ServerError(400, "invalid_request", "malformed chunk delimiter")
            chunks.append(data)
        return b"".join(chunks)

    def _read_json_body(self, *, allow_empty: bool = False) -> dict[str, Any]:
        transfer_encoding = (self.headers.get("Transfer-Encoding") or "").strip().lower()
        content_lengths = self.headers.get_all("Content-Length") or []
        if len(content_lengths) > 1:
            raise ServerError(400, "invalid_request", "duplicate Content-Length headers")

        if transfer_encoding:
            if "chunked" not in transfer_encoding:
                raise ServerError(
                    400,
                    "invalid_request",
                    f"unsupported Transfer-Encoding: {transfer_encoding!r}",
                )
            raw = self._read_chunked_body()
            if not raw:
                if allow_empty:
                    return {}
                raise ServerError(400, "invalid_request", "request body must not be empty")
        else:
            raw_len = content_lengths[0] if content_lengths else None
            if raw_len is None:
                if allow_empty:
                    return {}
                raise ServerError(400, "invalid_request", "missing JSON request body")
            try:
                length = int(raw_len)
            except ValueError:
                raise ServerError(400, "invalid_request", "invalid Content-Length header") from None
            if length < 0 or length > _MAX_REQUEST_BODY_BYTES:
                raise ServerError(
                    400,
                    "invalid_request",
                    f"Content-Length out of allowed range [0, {_MAX_REQUEST_BODY_BYTES}]",
                )
            if length == 0:
                if allow_empty:
                    return {}
                raise ServerError(400, "invalid_request", "request body must not be empty")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ServerError(400, "invalid_request", "truncated request body")

        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ServerError(400, "invalid_request", f"malformed JSON body: {exc}") from None
        if not isinstance(decoded, dict):
            raise ServerError(400, "invalid_request", "JSON request body must be an object")
        return decoded

    def _parse_route(self) -> tuple[str, str | None, str | None]:
        """Classify path into `(route_kind, session_id, action)`."""
        path = urllib.parse.urlsplit(self.path).path
        if path.startswith("/"):
            path = path[1:]
        if path.endswith("/") and len(path) > 0:
            path = path[:-1]
        if not path:
            return ("unknown", None, None)
        raw_parts = path.split("/")
        if any(seg == "" for seg in raw_parts):
            return ("unknown", None, None)
        parts = [urllib.parse.unquote(seg) for seg in raw_parts]
        if parts == ["v1", "model", "info"]:
            return ("model_info", None, None)
        if parts == ["v1", "sessions"]:
            return ("sessions", None, None)
        if len(parts) == 3 and parts[0] == "v1" and parts[1] == "sessions":
            return ("session_item", parts[2], None)
        if (
            len(parts) == 4
            and parts[0] == "v1"
            and parts[1] == "sessions"
            and parts[3] in ("stream", "snapshot", "rewind")
        ):
            return ("session_action", parts[2], parts[3])
        return ("unknown", None, None)

    def _dispatch(self, method: str) -> None:
        route, session_id, action = self._parse_route()
        try:
            if route == "model_info":
                if method != "GET":
                    self._method_not_allowed("GET")
                    return
                self._send_json(HTTPStatus.OK, self._service.model_info())
                return

            if route == "sessions":
                if method != "POST":
                    self._method_not_allowed("POST")
                    return
                body = self._read_json_body(allow_empty=True)
                result = self._service.create_session(
                    session_id=body.get("session_id"),
                    rewind_depth=body.get("rewind_depth"),
                )
                self._send_json(HTTPStatus.CREATED, result)
                return

            if route == "session_item":
                if method != "DELETE":
                    self._method_not_allowed("DELETE")
                    return
                assert session_id is not None
                result = self._service.delete_session(session_id)
                self._send_json(HTTPStatus.OK, result)
                return

            if route == "session_action":
                if method != "POST":
                    self._method_not_allowed("POST")
                    return
                assert session_id is not None and action is not None
                if action == "snapshot":
                    self._read_json_body(allow_empty=True)
                    result = self._service.snapshot_session(session_id)
                    self._send_json(HTTPStatus.OK, result)
                    return
                if action == "rewind":
                    body = self._read_json_body(allow_empty=False)
                    result = self._service.rewind_session(
                        session_id,
                        snapshot_id=body.get("snapshot_id"),
                        turns=body.get("turns"),
                    )
                    self._send_json(HTTPStatus.OK, result)
                    return
                if action == "stream":
                    self._handle_stream(session_id)
                    return

            raise ServerError(
                404,
                "not_found",
                f"unknown endpoint {self.path!r}",
            )
        except ServerError as exc:
            self._send_json(exc.status, exc.to_payload())
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.exception("Unhandled error serving %s %s", method, self.path)
            err = ServerError(500, "internal_error", f"internal server error: {exc}")
            self._send_json(err.status, err.to_payload())

    def _method_not_allowed(self, allow: str) -> None:
        err = ServerError(
            405,
            "method_not_allowed",
            f"method {self.command} is not allowed on {self.path}",
        )
        self._send_json(err.status, err.to_payload(), extra_headers={"Allow": allow})

    def _handle_stream(self, session_id: str) -> None:
        body = self._read_json_body(allow_empty=False)
        req = self._service.validate_stream_request(session_id, body)

        # Validation succeeded: commit to SSE response headers.
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        client_gone = False

        def _write_frame(event: str, payload: dict[str, Any]) -> bool:
            nonlocal client_gone
            if client_gone:
                return False
            try:
                self.wfile.write(_format_sse_frame(event, payload))
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                client_gone = True
                return False

        try:
            summary = self._service.stream_session(
                session_id,
                req,
                on_token=lambda ev: _write_frame("token", ev),
            )
        except ServerError as exc:
            _write_frame("error", exc.to_payload())
            return
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.exception("Unhandled error during SSE stream for session %s", session_id)
            _write_frame(
                "error",
                ServerError(500, "internal_error", f"internal server error: {exc}").to_payload(),
            )
            return

        if not client_gone:
            _write_frame("done", summary.to_event_dict())

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_PATCH(self) -> None:
        self._dispatch("PATCH")

    def do_OPTIONS(self) -> None:
        self._dispatch("OPTIONS")


class StatefulModelHTTPServer(ThreadingHTTPServer):
    """Cross-platform localhost TCP HTTP/SSE server wrapping `StatefulModelService`."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        service: StatefulModelService,
    ) -> None:
        self.service = service
        super().__init__(server_address, _StatefulRequestHandler)

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    @property
    def base_url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"


def _unlink_if_socket(sock_path: str) -> None:
    """Remove a stale Unix domain socket path, refusing to unlink non-socket files."""
    try:
        st = os.lstat(sock_path)
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(st.st_mode):
        raise FileExistsError(f"refusing to unlink non-socket path: {sock_path}")
    try:
        os.unlink(sock_path)
    except FileNotFoundError:
        return


if hasattr(socket, "AF_UNIX"):

    class StatefulModelUnixHTTPServer(
        socketserver.ThreadingMixIn,
        socketserver.UnixStreamServer,
    ):
        """Optional POSIX Unix domain socket HTTP/SSE server."""

        allow_reuse_address = True
        daemon_threads = True

        def __init__(self, socket_path: str, service: StatefulModelService) -> None:
            self.service = service
            self.socket_path = socket_path
            super().__init__(socket_path, _StatefulRequestHandler)

        def server_bind(self) -> None:
            super().server_bind()
            os.chmod(self.socket_path, 0o600)

        def server_close(self) -> None:
            super().server_close()
            try:
                _unlink_if_socket(self.socket_path)
            except FileExistsError:
                raise
            except OSError:
                pass


def create_server(
    service: StatefulModelService,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    unix_socket: str | Path | None = None,
) -> StatefulModelHTTPServer | Any:
    """Create a bound stateful HTTP/SSE server (TCP by default, or POSIX Unix socket)."""
    if unix_socket is not None:
        if not hasattr(socket, "AF_UNIX"):
            raise RuntimeError("Unix domain sockets are not supported on this platform")
        sock_path = str(unix_socket)
        _unlink_if_socket(sock_path)
        return StatefulModelUnixHTTPServer(sock_path, service)
    return StatefulModelHTTPServer((host, int(port)), service)


# --- CLI entry point ----------------------------------------------------------------


def _nonnegative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0 (got {value})")
    return value


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1 (got {value})")
    return value


def _valid_port(text: str) -> int:
    value = int(text)
    if value < 0 or value > 65535:
        raise argparse.ArgumentTypeError(f"port must be in [0, 65535] (got {value})")
    return value


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for `python -m src.serve.server`."""
    ap = argparse.ArgumentParser(
        prog="python -m src.serve.server",
        description="Stateful HTTP/SSE model server seam wrapping Gorgon ModelInterface.",
    )
    ap.add_argument(
        "--config",
        type=Path,
        required=True,
        help="path to model YAML config (loaded via src.model.blocks.load_config)",
    )
    ap.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="optional path to .safetensors weights (loaded via model.load)",
    )
    ap.add_argument(
        "--backend",
        choices=("auto", "mlx", "cuda"),
        default="auto",
        help="hardware backend resolved lazily via src.model.backend.get_backend (default: auto)",
    )
    ap.add_argument(
        "--host",
        default="127.0.0.1",
        help="TCP bind host (default: 127.0.0.1)",
    )
    ap.add_argument(
        "--port",
        type=_valid_port,
        default=8080,
        help="TCP bind port; 0 picks an ephemeral port (default: 8080)",
    )
    ap.add_argument(
        "--unix-socket",
        type=Path,
        default=None,
        help="optional POSIX Unix domain socket path instead of TCP",
    )
    ap.add_argument(
        "--max-concurrent",
        type=_positive_int,
        default=None,
        help="explicit cap on concurrent live sessions (overrides --memory-budget-mb)",
    )
    ap.add_argument(
        "--memory-budget-mb",
        type=_positive_int,
        default=None,
        help="session state memory budget in MiB (divided by per_session_state_bytes)",
    )
    ap.add_argument(
        "--rewind-depth",
        type=_nonnegative_int,
        default=32,
        help="default per-session RewindTree LRU depth; 0 disables rewind (default: 32)",
    )
    ap.add_argument(
        "--max-ctx",
        type=_positive_int,
        default=None,
        help="maximum context length advertised by /v1/model/info (default: config.seq_len)",
    )
    ap.add_argument(
        "--tokenizer",
        choices=("qwen3", "qwen25", "olmo"),
        default=None,
        help="optional tokenizer for `prompt` encoding and token text decoding",
    )
    ap.add_argument(
        "--byte-fallback",
        action="store_true",
        default=False,
        help="use ByteTokenizer for `prompt` encoding and token text decoding",
    )
    ap.add_argument(
        "--token-quantum",
        type=_positive_int,
        default=6,
        help="tokens decoded per worker quantum when interleaving concurrent streams (default: 6)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="backend RNG seed before model initialization (default: 0)",
    )
    return ap


def _load_optional_tokenizer(args: argparse.Namespace) -> Any | None:
    if args.byte_fallback and args.tokenizer is not None:
        raise SystemExit("pass at most one of --byte-fallback or --tokenizer")
    if not args.byte_fallback and args.tokenizer is None:
        return None
    from ..data.tokenize import (
        ByteTokenizer,
        load_olmo_tokenizer,
        load_qwen3_tokenizer,
        load_qwen25_tokenizer,
    )

    if args.byte_fallback:
        return ByteTokenizer()
    if args.tokenizer == "qwen3":
        return load_qwen3_tokenizer()
    if args.tokenizer == "qwen25":
        return load_qwen25_tokenizer()
    return load_olmo_tokenizer()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for `python -m src.serve.server`."""
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.byte_fallback and args.tokenizer is not None:
        parser.error("pass at most one of --byte-fallback or --tokenizer")

    if args.unix_socket is not None and not hasattr(socket, "AF_UNIX"):
        parser.error("--unix-socket is only supported on POSIX hosts with AF_UNIX")

    # Lazy imports preserve the portable hardware seam.
    from ..model.backend import get_backend
    from ..model.blocks import load_config

    cfg = load_config(str(args.config))
    tok = _load_optional_tokenizer(args)
    if tok is not None and tok.vocab_size > cfg.vocab_size:
        raise SystemExit(
            f"tokenizer vocab {tok.vocab_size} exceeds model vocab {cfg.vocab_size} "
            f"({args.config})"
        )

    backend = get_backend(args.backend)
    backend.seed(args.seed)
    model = backend.model_cls(cfg)
    if args.weights is not None:
        model.load(str(args.weights))
        print(f"[server] loaded weights: {args.weights}", file=sys.stderr)

    memory_budget_bytes = (
        int(args.memory_budget_mb) * 1024 * 1024
        if args.memory_budget_mb is not None
        else None
    )
    with StatefulModelService(
        model,
        to_numpy=backend.to_numpy,
        backend_name=backend.name,
        max_concurrent=args.max_concurrent,
        memory_budget_bytes=memory_budget_bytes,
        default_rewind_depth=args.rewind_depth,
        max_ctx=args.max_ctx,
        tokenizer=tok,
        token_quantum=args.token_quantum,
    ) as service:
        server = create_server(
            service,
            host=args.host,
            port=args.port,
            unix_socket=args.unix_socket,
        )

        listen_target = (
            f"unix://{args.unix_socket}" if args.unix_socket is not None else server.base_url
        )
        print(
            f"[server] listening on {listen_target} (backend={backend.name}, "
            f"vocab={cfg.vocab_size}, rewind_depth={args.rewind_depth})",
            file=sys.stderr,
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n[server] shutting down", file=sys.stderr)
        finally:
            server.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

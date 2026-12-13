# Tasks

## 1. Portable Stateful Service Core & Seam Guard

- [x] 1.1 Implement `StatefulModelService` and structured error types in `src/serve/server.py` wrapping `ModelInterface` via `SessionStore`, `SessionHistory`/`RewindTree`, `src/serve/generate.py`, and `src/serve/sampling.py` (supporting `model_info`, `create_session`, `delete_session`, `stream_session` with fresh-session `prefill` vs live/rewound delta `step` and zero live LSP masking, `snapshot_session`, `rewind_session`, per-snapshot token context restoration, and thread-safe `RLock` execution). Verify with `.venv/bin/python -m pytest tests/test_serve_server.py -k "service"`.
- [x] 1.2 Register `"src.serve.server"` in `tests/test_import_guard.py::PORTABLE_MODULES` and verify both the hardware-seam guard and LSP-isolation guard pass in fresh subprocesses via `.venv/bin/python -m pytest tests/test_import_guard.py`.

## 2. HTTP/SSE Transport, 5-Endpoint Contract & CLI Lifecycle

- [x] 2.1 Implement the stdlib `ThreadingHTTPServer` transport (`StatefulModelHTTPServer`, `create_server`, optional POSIX `UnixStreamServer` guarded by `hasattr(socket, "AF_UNIX")`) and request handler in `src/serve/server.py` exposing `GET /v1/model/info`, `POST /v1/sessions`, `DELETE /v1/sessions/{id}`, `POST /v1/sessions/{id}/stream` (flushed SSE `event: token` / `event: done` / `event: error` frames with `Connection: close` and clean client-disconnect handling), `POST /v1/sessions/{id}/snapshot`, and `POST /v1/sessions/{id}/rewind`, with boundary validation and JSON error envelopes (`400`, `404`, `405`, `409`, `500`). Verify with `.venv/bin/python -m pytest tests/test_serve_server.py -k "http or sse or error or lifecycle"`.
- [x] 2.2 Add the `python -m src.serve.server` CLI entry point (`build_arg_parser`, `main`) with lazy `src.model.backend.get_backend()` loading (`auto`, `mlx`, `cuda`), `--config`, `--weights`, `--host`, `--port`, `--unix-socket`, `--max-concurrent`, `--memory-budget-mb`, `--rewind-depth`, `--max-ctx`, and `--byte-fallback` / `--tokenizer` options. Verify CLI argument parsing and validation via `.venv/bin/python -m pytest tests/test_serve_server.py -k "cli"`.

## 3. Streaming & Rewind Parity Tests (Portable + Real Backends)

- [x] 3.1 Add portable end-to-end HTTP/SSE parity tests in `tests/test_serve_server.py` (using ephemeral `port=0` loopback server and deterministic `FakeModel`) proving that multi-turn streaming output (fresh `prefill` + live delta `step`, greedy & seeded sampling, `max_new_tokens=0` delta ingest, `eos_ids` termination, repetition controls) and exact turn-boundary `snapshot`/`rewind` (by `snapshot_id`, relative `turns`, repeated branching immutability, LRU session & snapshot eviction) match `src/serve/sessions.py` and `src/serve/rewind.py` token-for-token. Verify with `.venv/bin/python -m pytest tests/test_serve_server.py`.
- [x] 3.2 Add backend-gated parity test(s) in `tests/test_serve_server.py` exercising the HTTP/SSE server over real `MLXMambaModel` (when `mlx` is installed) and `CUDAMambaModel` (CPU/CUDA when `torch` is installed) against direct `SessionStore` + `SessionHistory` to prove exact turn-boundary rewind and streaming parity across both backends. Verify with `.venv/bin/python -m pytest tests/test_serve_server.py -k "backend"`.

## 4. Living Documentation & Final Verification

- [x] 4.1 Update `docs/feature-matrix.md` (`HARNESS-1` row -> `Portable: done`, `MLX: done`, `CUDA: done`, `Status: Shipped`) and add the matching `## Cross-platform Rust harness` / `HARNESS-1` row to `docs/test-plan.md` documenting unit, integration, and edge-case coverage.
- [x] 4.2 Run the full verification sweep: `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_serve.py tests/test_rewind_entry_point.py tests/test_serve_server.py -q -rs` and confirm all tests pass with zero failures.

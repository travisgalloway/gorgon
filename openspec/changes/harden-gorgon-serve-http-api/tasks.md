# Tasks: `harden-gorgon-serve-http-api`

## Sub-issue 1a — RLVR Admin Path Safety, Idempotency & JSON Envelopes
- [ ] Add canonical path-allowlist validation for `weights_path` and `config_path` in `harness/crates/gorgon-serve/src/http/rlvr.rs` (`reload_weights`, `wake_engine`).
- [ ] Enforce monotonic/idempotent `policy_version` check on `POST /v1/admin/reload_weights` (return idempotent `200` on exact duplicate or `409` on stale version).
- [ ] Replace `axum::Json<T>` with `Bytes` + `serde_json::from_slice` and structured `{"error": {"code", "message"}}` envelopes in `rlvr.rs`.
- [ ] Add unit & `axum` integration tests covering traversal rejection, stale/duplicate `policy_version`, and malformed JSON envelopes (`cargo test -p gorgon-serve`).

## Sub-issue 1b — Sampling Bounds, `503` Lifecycle Mapping, `?alt=` & `/healthz` Parity
- [ ] Validate `temperature` (finite `>= 0.0`), `top_p` (finite in `(0.0, 1.0]`), and `max_tokens` bounds in `harness/crates/gorgon-serve/src/scheduler.rs` and `openai.rs`/`anthropic.rs`/`genai.rs`.
- [ ] Map `ServeError::SchedulerClosed` to HTTP `503` across `openai.rs`, `anthropic.rs`, and `genai.rs`.
- [ ] Validate `?alt=` query parameter in `genai.rs::model_action` (`400 INVALID_ARGUMENT` on unsupported values).
- [ ] Align `/healthz` schema across routers and replace legacy `'gorgon-v2'` default `model_id` in `anthropic.rs:51` and `scheduler.rs:103`.
- [ ] Run `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)`.

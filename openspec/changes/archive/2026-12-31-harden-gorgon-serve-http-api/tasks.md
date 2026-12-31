# Tasks: `harden-gorgon-serve-http-api`

## Sub-issue 1a — RLVR Admin Path Safety, Idempotency & JSON Envelopes
- [x] Add canonical path-allowlist validation (`weights_allowlist_root` + `--rlvr-weights-root` in `harness/crates/gorgon-serve/src/main.rs`) for `weights_path` and `config_path` in `harness/crates/gorgon-serve/src/http/rlvr.rs` (`reload_weights`, `wake_engine`).
- [x] Enforce monotonic/idempotent `policy_version` check on `POST /v1/admin/reload_weights` (return idempotent `200` on exact duplicate or `409` on stale/conflicting version, with read pre-check and write-lock commit re-check).
- [x] Replace `axum::Json<T>` with `Bytes` + `serde_json::from_slice` and structured `{"error": {"code", "message"}}` envelopes across `rlvr.rs` (`rollout_group`, `reload_weights`, `wake_engine`, `sleep_engine`).
- [x] Add unit & `axum` integration tests covering traversal/symlink rejection, stale/duplicate `policy_version`, and malformed JSON envelopes (`cargo test -p gorgon-serve`).

## Sub-issue 1b — Sampling Bounds, `503` Lifecycle Mapping, `?alt=` & `/healthz` Parity
- [x] Validate `temperature` (finite `>= 0.0`), `top_p` (finite in `(0.0, 1.0]`), and `max_tokens` (`1..=32768`) via `SamplingParams::validate()` in `harness/crates/gorgon-serve/src/scheduler.rs` and verify propagation across `openai.rs`, `anthropic.rs`, and `genai.rs`.
- [x] Map `ServeError::SchedulerClosed` to HTTP `503 Service Unavailable` across `openai.rs`, `anthropic.rs`, and `genai.rs` (`handle_generate_content`, `handle_stream_generate_content`).
- [x] Validate `?alt=` query parameter in `genai.rs::model_action` (`400 INVALID_ARGUMENT` on unsupported values other than omitted or `"sse"`).
- [x] Align `/healthz` schema across `http/mod.rs` and `http/rlvr.rs` (including `"model"` on `rlvr_healthz`) and replace legacy `"gorgon-v2"` default `model_id` in `anthropic.rs:56` and `scheduler.rs:106` with `"gorgon-0.1.0"`.
- [x] Add unit & `axum` integration tests for invalid sampling bounds, `503` on closed scheduler, invalid `?alt=`, and `/healthz` + default `model_id` parity, then run `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)`.

# Proposal: Harden `gorgon-serve` HTTP & RLVR Boundary Validation, Envelopes, and Policy Reload Safety

- **Audit Finding IDs:** `API-4c5e86bb`, `API-a00db3b3`, `API-6f98f9d6`, `API-3576e097`, `API-fd289344`, `API-f94005fa`, `API-bdba5d91`, `API-dfdc2fe9`
- **Review Report:** `docs/reviews/2026-12-31-api.md`
- **Feature Matrix Rows:** `HARNESS-5`, `HARNESS-9`, `HARNESS-10`

## Scope
Harden the local/pod-only Rust `gorgon-serve` HTTP API (`harness/crates/gorgon-serve/src/http/` and `scheduler.rs`):
1. Validate and canonicalize `weights_path` / `config_path` against an allowlisted root directory in `rlvr.rs` (`reload_weights`, `wake_engine`).
2. Enforce monotonic / idempotent `policy_version` handling on `POST /v1/admin/reload_weights`.
3. Standardize structured JSON error envelopes (`{"error": {"code": ..., "message": ...}}`) across RLVR endpoints, replacing raw `axum::Json` plain-text rejections.
4. Validate sampling parameters (`temperature` finite `>= 0`, `top_p` finite in `(0, 1]`, bounded `max_tokens`) in `SchedulerHandle::submit` and HTTP adapters (`openai.rs`, `anthropic.rs`, `genai.rs`).
5. Map `ServeError::SchedulerClosed` to HTTP `503 Service Unavailable`, validate `?alt=` on `streamGenerateContent` (`400 INVALID_ARGUMENT`), unify `/healthz` schemas, and replace legacy `'gorgon-v2'` default `model_id` with `gorgon-0.1.0`.

## Non-Goals
- Remote/public authentication or bearer tokens (`gorgon-serve` is strictly local/training-pod only).
- Changes to the deprecated Python server (`src/serve/server.py`).

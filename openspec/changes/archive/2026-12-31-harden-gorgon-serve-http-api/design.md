# Design: Harden `gorgon-serve` HTTP & RLVR Boundary Validation, Envelopes, and Policy Reload Safety

## Context

See [proposal.md](./proposal.md) for audit findings (`docs/reviews/2026-12-31-api.md`) and tracking issues (`#659`, `#660`, `#661`).

Following the Burn-only cutover (`#669`), `harness/crates/gorgon-serve` is a pure-Rust (`unsafe_code = "forbid"`) local and training-pod HTTP/SSE server exposing:
- Multi-protocol generation routes in `harness/crates/gorgon-serve/src/http/{mod.rs,openai.rs,anthropic.rs,genai.rs}` backed by `SchedulerHandle` (`harness/crates/gorgon-serve/src/scheduler.rs`).
- RLVR grouped rollout and policy lifecycle admin routes in `harness/crates/gorgon-serve/src/http/rlvr.rs` backed by `Arc<RlvrState>` (`BurnGorgonEngine`).

This change hardens input validation, error envelopes, lifecycle status codes, and path/version safety across Linux, macOS, and Windows without adding remote authentication (`gorgon-serve` is local/pod-only).

## Goals / Non-Goals

**Goals:**
- Enforce canonical path-allowlist confinement for `weights_path` and `config_path` in `rlvr.rs` (`reload_weights`, `wake_engine`) across Linux, macOS, and Windows.
- Enforce race-free monotonic and idempotent `policy_version` transitions on `POST /v1/admin/reload_weights`.
- Standardize RLVR JSON error envelopes (`{"error": {"code", "message"}}`) and replace `axum::Json<T>` extractors with `Bytes` + `serde_json::from_slice`.
- Centralize sampling parameter validation (`temperature`, `top_p`, `max_tokens`) in `SamplingParams::validate()` called by `SchedulerHandle::submit`.
- Map `ServeError::SchedulerClosed` to HTTP `503 Service Unavailable` across `openai.rs`, `anthropic.rs`, and `genai.rs`.
- Reject unsupported `?alt=` query values on `streamGenerateContent` with `400 INVALID_ARGUMENT`.
- Align `/healthz` schemas across `http/mod.rs` and `http/rlvr.rs`, and replace remaining `"gorgon-v2"` default `model_id` strings with `"gorgon-0.1.0"`.

**Non-Goals:**
- Remote/public authentication, bearer tokens, or TLS termination.
- Changes to the deprecated Python server (`src/serve/server.py`).
- Breaking changes to `src/train/rollout_client.py` (all RLVR responses remain backward-compatible with `RolloutClient`).

## Architecture & Request Validation Flow

```mermaid
flowchart TD
    subgraph MultiProtocol["Multi-Protocol HTTP Adapters (openai.rs, anthropic.rs, genai.rs)"]
        Req["HTTP Request (Bytes + Query)"] --> AltCheck["genai.rs: ?alt= must be None or 'sse'"]
        AltCheck -->|invalid| Err400["400 Bad Request (Protocol Native Envelope)"]
        AltCheck -->|valid| BuildReq["Build GenerationRequest { prompt_tokens, sampling }"]
        BuildReq --> Submit["SchedulerHandle::submit (scheduler.rs)"]
        Submit --> Val["SamplingParams::validate()\ntemp finite >= 0\ntop_p finite in (0, 1]\nmax_tokens in 1..=32768"]
        Val -->|Err(BadRequest)| Err400
        Val -->|Ok| Send["std_mpsc::Sender::send"]
        Send -->|Err(SchedulerClosed)| Err503["503 Service Unavailable (Protocol Native Envelope)"]
        Send -->|Ok| Worker["Inference Worker Thread"]
    end

    subgraph RlvrAdmin["RLVR Admin & Rollout Routes (http/rlvr.rs)"]
        RlvrReq["HTTP Request (Bytes)"] --> ParseJson["serde_json::from_slice"]
        ParseJson -->|Err| Rlvr400["400 {'error': {'code': 'invalid_json', 'message': ...}}"]
        ParseJson -->|Ok| PathCheck["resolve_allowlisted_path()\ncanonicalize(root) & canonicalize(path)\npath.starts_with(root) && is_file()"]
        PathCheck -->|Err| RlvrPath400["400 {'error': {'code': 'invalid_path', 'message': ...}}"]
        PathCheck -->|Ok| VerCheck["policy_version check (read pre-check + write commit check)"]
        VerCheck -->|"< active or conflicting =="| Rlvr409["409 {'error': {'code': 'stale_policy_version', 'message': ...}}"]
        VerCheck -->|"== active & same canonical paths"| RlvrIdem["200 {'status': 'ok', 'idempotent': true, 'cache_evicted': false}"]
        VerCheck -->|"> active"| LoadSwap["spawn_blocking BurnGorgonEngine::load\n-> policy.write() -> cache.lock() swap"]
        LoadSwap --> Rlvr200["200 {'status': 'ok', 'cache_evicted': true, ...}"]
    end
```

## Decisions

### 1. Canonical Path-Allowlist Confinement (`rlvr.rs`, `main.rs`)
- **Decision:** Add `weights_allowlist_root: Option<PathBuf>` to `RlvrState` with builder `.with_weights_root(root: PathBuf)` and CLI flag `--rlvr-weights-root <DIR>` in `harness/crates/gorgon-serve/src/main.rs`. When `--rlvr-weights-root` is omitted, default it to the canonicalized parent directory of `--weights` (or `--bundle`) when present. Implement `resolve_allowlisted_path(raw: &str, root: Option<&Path>) -> Result<PathBuf, Response>` using `std::fs::canonicalize` on both `root` and `Path::new(raw)`, verifying `canonical_path.starts_with(&canonical_root)` and `canonical_path.is_file()`.
- **Rationale:** `std::fs::canonicalize` resolves `..`, `.`, and symlinks across Linux, macOS (`/var` -> `/private/var`), and Windows (`\\?\` extended paths), ensuring `Path::starts_with` performs component-wise prefix matching without prefix-collision bugs (e.g., `/tmp/weights2` does not match `/tmp/weights`).
- **Alternatives considered:** Lexical `..` string filtering was rejected because symlinks inside an allowed directory could still escape to arbitrary host paths.

### 2. Monotonic & Idempotent `policy_version` Enforcement (`rlvr.rs`)
- **Decision:** Store canonicalized `last_weights_path` and `last_config_path` alongside `ActivePolicy` (or inside `ActivePolicy` under the existing `RwLock<ActivePolicy>` so `(engine, policy_version, epoch, weights_path, config_path)` are checked atomically under a single lock). In `reload_weights`:
  1. Acquire `state.policy.read()` *before* calling `spawn_blocking(BurnGorgonEngine::load_from_files_with_precision)`:
     - If `req.policy_version < guard.policy_version`: return `409 Conflict` (`code: "stale_policy_version"`).
     - If `req.policy_version == guard.policy_version`: if `guard.engine.is_some()` and canonical `(weights_path, config_path)` match `(guard.weights_path, guard.config_path)`, return idempotent `200 OK` (`{"status": "ok", "policy_version": ..., "idempotent": true, "cache_evicted": false, "evicted_entries": 0}`); otherwise return `409 Conflict` (`code: "stale_policy_version"`).
  2. After loading `new_engine`, acquire `state.policy.write()` -> `state.cache.lock()` (preserving the fixed lock order) and re-check `req.policy_version` against `policy_guard.policy_version` to eliminate TOCTOU races between concurrent reloads.
- **Rationale:** Fast-path read check avoids expensive safetensors disk/GPU reloads on retried duplicate requests or stale versions, while the write-lock re-check guarantees linearizability under concurrent callers.
- **Alternatives considered:** Holding `policy.write()` across disk/GPU loading was rejected because it would stall in-flight rollouts during weight load.

### 3. Structured RLVR JSON Error Envelopes & `Bytes` Parsing (`rlvr.rs`)
- **Decision:** Update `json_error(status: StatusCode, code: &str, msg: impl Into<String>) -> Response` to emit:
  ```json
  { "error": { "code": "<code_str>", "message": "<msg>" } }
  ```
  Replace `Json<T>` extractors in `rollout_group`, `reload_weights`, and `wake_engine` with `body: Bytes` + `serde_json::from_slice(&body)` (for `wake_engine`, treat empty/whitespace-only body as `WakeRequest::default()`). On sleeping engine `503` in `rollout_group`, return:
  ```json
  {
    "error": { "code": "engine_sleeping", "message": "rollout engine is sleeping; call /v1/admin/wake first" },
    "sleeping": true,
    "policy_version": 0
  }
  ```
- **Rationale:** Matches `openai.rs`, `anthropic.rs`, and `genai.rs` (all of which already use `Bytes` + `serde_json::from_slice` with structured `{"error": {...}}` objects), eliminates axum plain-text `400`/`422` rejections, and keeps `RolloutClient._request_json` working cleanly (`parsed.get("error")` remains truthy).

### 4. Centralized Sampling Bounds Validation (`scheduler.rs` + HTTP Adapters)
- **Decision:** Add `pub const MAX_GENERATION_TOKENS: usize = 32_768;` and `SamplingParams::validate(&self) -> Result<()>` in `harness/crates/gorgon-serve/src/scheduler.rs`:
  - `if !self.temperature.is_finite() || self.temperature < 0.0` -> `Err(ServeError::BadRequest(...))`
  - `if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0` -> `Err(ServeError::BadRequest(...))`
  - `if self.max_tokens == 0 || self.max_tokens > MAX_GENERATION_TOKENS` -> `Err(ServeError::BadRequest(...))`
  Invoke `req.sampling.validate()?` at the start of `SchedulerHandle::submit`.
- **Rationale:** Single source of truth prevents drift across OpenAI, Anthropic, GenAI, and direct Rust callers, and stops `NaN` temperature from bypassing `<= 1e-5` greedy checks in the sampler.

### 5. `ServeError::SchedulerClosed` -> HTTP `503 Service Unavailable` (`openai.rs`, `anthropic.rs`, `genai.rs`)
- **Decision:** Pattern-match `state.scheduler.submit(...)` errors in `openai.rs`, `anthropic.rs`, and `genai.rs` (`handle_generate_content` and `handle_stream_generate_content`):
  - `Err(ServeError::SchedulerClosed)` -> HTTP `503 Service Unavailable` (`openai_error(SERVICE_UNAVAILABLE, "service_unavailable", ...)`, `anthropic_error(SERVICE_UNAVAILABLE, "overloaded_error", ...)`, `genai_error(SERVICE_UNAVAILABLE, "UNAVAILABLE", ...)`).
  - `Err(ServeError::BadRequest(msg))` -> HTTP `400 Bad Request` with protocol-native invalid-request code.
  - Other `Err(e)` -> HTTP `500 Internal Server Error`.
- **Rationale:** Allows clients and orchestrators to distinguish transient server shutdown/unavailability (`503`) from malformed client requests (`400`).

### 6. Strict `?alt=` Validation on `streamGenerateContent` (`genai.rs`)
- **Decision:** In `harness/crates/gorgon-serve/src/http/genai.rs::model_action`, match `query.alt.as_deref()`:
  - `None | Some("sse")` -> `handle_stream_generate_content(&state, req).await`
  - `Some(other)` -> `genai_error(StatusCode::BAD_REQUEST, "INVALID_ARGUMENT", format!("unsupported alt='{other}' for streamGenerateContent; expected 'sse'"))`
- **Rationale:** Eliminates silent downgrade to non-streaming responses on typos or unsupported wire formats.

### 7. `/healthz` Schema Parity and `gorgon-0.1.0` Default `model_id` (`http/mod.rs`, `http/rlvr.rs`, `http/anthropic.rs`, `scheduler.rs`, `main.rs`)
- **Decision:**
  - Replace `"gorgon-v2"` with `"gorgon-0.1.0"` in `harness/crates/gorgon-serve/src/scheduler.rs` (`SchedulerConfig::default`) and `harness/crates/gorgon-serve/src/http/anthropic.rs` (`default_model`).
  - Add `model_id: String` (default `"gorgon-0.1.0"`, wired from `--model-id` in `main.rs`) to `RlvrState`, and include `"model": state.model_id` in `rlvr_healthz` alongside `"status"`, `"policy_version"`, `"sleeping"`, and `"cache_entries"`.
- **Rationale:** Both routers now expose the canonical `{"status": ..., "model": ...}` base contract while preserving RLVR-specific fields expected by `RolloutClient.healthz()`.

## Risks / Trade-offs

- **[Cold-start `--rlvr-only` without `--weights` or `--rlvr-weights-root`]** -> Mitigation: When `weights_allowlist_root` is `None`, `/v1/admin/reload_weights` and `/v1/admin/wake` fail closed with `400 invalid_path` explaining that `--rlvr-weights-root` must be configured; unit tests configure an explicit temp directory root via `RlvrState::with_weights_root(dir)`.
- **[Existing unit tests in `rlvr.rs` asserting `body["error"].is_string()` or non-monotonic reloads]** -> Mitigation: Update `rlvr.rs` tests to assert `body["error"]["code"]` and `body["error"]["message"]`, pass `with_weights_root(tmp_dir)` in fixtures, and add dedicated tests for traversal rejection, stale/duplicate `policy_version`, and malformed JSON envelopes.
- **[`MAX_GENERATION_TOKENS = 32_768` cap]** -> Mitigation: Matches `--mtp-max-ctx` default (`32768`) and prevents unbounded memory/latency DoS; can be raised in a future change if context length expands.

## Migration Plan

1. Implement Sub-issue 1a (`rlvr.rs`, `main.rs` `--rlvr-weights-root` wiring, and `rlvr.rs` tests) and verify with `cargo test -p gorgon-serve`.
2. Implement Sub-issue 1b (`scheduler.rs`, `openai.rs`, `anthropic.rs`, `genai.rs`, `http/mod.rs`, and `tests/http_protocols.rs`) and verify with full Rust workspace gates (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`).
3. Rollback is a clean single-PR revert with zero on-disk schema or checkpoint format changes.

//! Multi-protocol `axum` HTTP/SSE router for `gorgon-serve`.
//!
//! - Phase 1 (Primary): Google GenAI native protocol (`/v1beta/models/...`)
//! - Phase 2: Anthropic Messages API (`/v1/messages`)
//! - Phase 3: OpenAI Chat Completions API (`/v1/chat/completions`, `/v1/models`, `/healthz`)

pub mod anthropic;
pub mod genai;
pub mod openai;

use axum::extract::State;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};

use crate::scheduler::SchedulerHandle;

#[derive(Clone)]
pub struct AppState {
    pub scheduler: SchedulerHandle,
}

/// Build the complete multi-protocol `axum` router.
pub fn build_router(scheduler: SchedulerHandle) -> Router {
    let state = AppState { scheduler };
    Router::new()
        .route("/healthz", get(healthz))
        // Phase 1: Google GenAI v1beta
        .route("/v1beta/models", get(genai::list_models))
        .route("/v1beta/models/{model_action}", post(genai::model_action))
        // Phase 2: Anthropic Messages
        .route("/v1/messages", post(anthropic::messages))
        // Phase 3: OpenAI Chat Completions
        .route("/v1/models", get(openai::list_models))
        .route("/v1/chat/completions", post(openai::chat_completions))
        .with_state(state)
}

async fn healthz(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "model": state.scheduler.model_id(),
    }))
}

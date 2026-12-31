//! Pure-Rust Candle local inference server for Gorgon 0.1.0.
//!
//! Provides the `Engine` trait and Candle Gorgon 0.1.0 implementation, turn-boundary
//! LRU prefix state caching, ReplaySSM speculative decoding, Tier 1 token-quantum
//! scheduling, and multi-protocol HTTP/SSE adapters (Google GenAI v1beta,
//! Anthropic Messages, and OpenAI Chat Completions).

pub mod chat_template;
pub mod engine;
pub mod error;
pub mod http;
pub mod json_mask;
pub mod prefix_cache;
pub mod scheduler;
pub mod speculative;
pub mod stream_fsm;
pub mod think_guard;
pub mod tokenizer;

pub use chat_template::{render_chatml, CanonicalRequest, ChatRole, ChatTurn, ToolSpec};
pub use engine::{
    BatchedEngineState, BurnDevice, BurnEngineState, BurnGorgonEngine, BurnReplayBuffer,
    CandleEngineState, CandleGorgonEngine, CandleReplayBuffer, Engine, EngineLogits, EngineState,
    ReplayBuffer, RolloutGroupOutput, RolloutGroupRequest, RolloutLaneOutput,
    RolloutRoutingCapture, StateSnapshot, VerifyBlockOutput, WeightPrecision,
};
pub use error::{Result, ServeError};
pub use http::rlvr::{build_rlvr_router, RlvrState};
pub use http::{build_router, build_router_with_rlvr};
pub use json_mask::JsonLogitMask;
pub use prefix_cache::PrefixStateCache;
pub use scheduler::{
    FinishReason, GenerationEvent, GenerationRequest, SamplingParams, SchedulerConfig,
    SchedulerHandle,
};
pub use speculative::{
    DraftSource, SpecRoundOutcome, SpeculativeConfig, SpeculativeDecoder, SpeculativeStats,
    SuffixDecoder,
};
pub use stream_fsm::{StreamFsmEvent, StreamTagFsm};
pub use think_guard::{
    ReasoningEffort, ServeTelemetryEvent, ThinkLoopGuard, ThinkLoopReason, THINK_BUDGET_HIGH,
    THINK_BUDGET_LOW, THINK_BUDGET_MEDIUM, THINK_BUDGET_NONE,
};
pub use tokenizer::ServeTokenizer;

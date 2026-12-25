//! Cross-platform streaming HTTP/SSE model client, `<tool_call>` parser/validator,
//! generic LRU turn-boundary `RewindTree<T>`, and OpenAI-compatible fallback client.

pub mod error;
pub mod openai;
pub mod protocol;
pub mod rewind;
pub mod sse;
pub mod stateful;
pub mod tool_call;

pub use error::{ClientError, ClientTimeouts};
pub use openai::{
    ChatMessage, OpenAiCompatClient, OpenAiFunctionDelta, OpenAiStreamChunk, OpenAiToolCallDelta,
    OpenAiTurnResult, OpenAiUsage, ReasoningEffort,
};
pub use protocol::{
    CreateSessionRequest, CreateSessionResponse, DeleteSessionResponse, ModelInfo, RewindTarget,
    ServerErrorDetail, ServerErrorEnvelope, SnapshotResponse, StreamEvent, StreamInput,
    StreamRequest,
};
pub use rewind::RewindTree;
pub use sse::{SseDecoder, SseFrame};
pub use stateful::{EventStream, StatefulModelClient};
pub use tool_call::{
    is_mcp_tool_name, parse_mcp_tool_name, parse_tool_calls, validate_call_against_tools,
    IncrementalToolCallParser, SchemaValidationResult, ToolCall, ToolSchema, ToolStreamEvent,
};

//! Cross-platform Rust coding-agent runtime for Gorgon.
//!
//! Provides the autonomous ReAct execution loop with anti-spin circuit breakers,
//! staged two-tier context compaction, capability-adaptive planning with out-of-history
//! `{PLAN}` injection, SHA-256 read-before-write safety gates, turn-boundary rewind-on-failure
//! over `StatefulModelClient` and `OpenAiCompatClient`, and the headless benchmark runner.
//!
//! Hard architectural boundary: zero live LSP tools (`tsserver`, `tsc`, `lsp_*`, `diagnostics`,
//! `VocabTrie`, `CompletionMasker`) are registered anywhere in this crate.

pub mod backend;
pub mod benchmark;
pub mod compaction;
pub mod error;
pub mod explore;
pub mod planning;
pub mod runtime;
pub mod safety;
pub mod telemetry;
pub mod tts;

pub use backend::{
    format_messages_prompt, AgentModelBackend, BoxFuture, GenerationOptions, ModelTurnOutput,
    OpenAiBackend, ScriptedBackend, StatefulBackend,
};
pub use benchmark::{
    compute_pass_at_k, default_mvp_tasks, run_benchmark, run_poc_stress_checks, BenchmarkOptions,
    BenchmarkRunSummary, BenchmarkStage, BenchmarkTask, PocCheckResult, TaskExecutionResult,
};
pub use compaction::{
    deterministic_narrative_summary, elide_observation_content, estimate_text_tokens,
    estimate_tokens, partition_conversation, CompactionConfig, CompactionReport, ContextCompactor,
    TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN,
};
pub use error::AgentError;
pub use explore::{
    explore_tool_descriptor, extract_explore_referenced_files, stamp_explore_source_blocks,
    truncate_utf8_bytes, workspace_has_code_graph_markers, ExploreBackend, ExploreConfig,
    ExploreMode, ExploreRequest, ExploreResponse, SpannerCgExploreAdapter, StampedExploreOutput,
    DEFAULT_EXPLORE_MAX_FILES, DEFAULT_EXPLORE_MAX_OUTPUT_BYTES, DEFAULT_EXPLORE_TIMEOUT,
    EXPLORE_FALLBACK_HINT, MAX_EXPLORE_MAX_FILES, MIN_EXPLORE_MAX_FILES,
};
pub use gorgon_client::ReasoningEffort;
pub use planning::{
    parse_plan_markdown, resolve_planning_policy, PlanItem, PlanManager, PlanningPolicy,
};
pub use runtime::{
    agent_tool_descriptors, agent_tool_descriptors_with_command,
    agent_tool_descriptors_with_options, canonical_call_bytes, AgentConfig, AgentRunResult,
    AgentRuntime, AgentTurn, AntiSpinCircuitBreaker, CircuitBreakerAction, JsonlTrajectoryLogger,
    RunStatus, ToolObservation, TrajectoryTelemetry, WorkspaceToolDispatcher,
    DEFAULT_IDENTICAL_RESULT_WARN_THRESHOLD, DEFAULT_IDENTICAL_RESULT_WRAPUP_THRESHOLD,
    DEFAULT_MAX_GEN_TOKENS, DEFAULT_MAX_TURNS, DEFAULT_OSCILLATION_REDIRECT_CYCLES,
    DEFAULT_OSCILLATION_TERMINATE_CYCLES, DEFAULT_REDIRECTION_THRESHOLD, DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TERMINATION_THRESHOLD,
};
pub use safety::{
    check_test_ratchet, is_test_file_path, resolve_contained_existing, resolve_contained_for_write,
    sha256_hex, FileReadRecord, FileReadRegistry, ScopeViolation, WriteScopeGuard,
    WriteScopePolicy, BLOCKED_SCOPE_DENIED_CODE,
};
pub use telemetry::{FailureCounters, FailureEvent, FailureMode};
pub use tts::{
    CriticRequest, CriticScorer, DistinguishingTest, HttpCriticScorer, NoopCriticScorer,
    TtsCandidateSummary, TtsConfig, TtsOrchestrator, TtsRunResult, TtsTelemetry,
    HARD_MAX_CANDIDATES, HARD_MAX_DEBUG_ROUNDS, HARD_MAX_DISTINGUISHING_TESTS,
};

#[cfg(test)]
mod zero_lsp_contract_tests {
    use super::*;

    #[test]
    fn agent_tool_registry_strictly_excludes_live_lsp_primitives() {
        let descriptors = agent_tool_descriptors();
        assert_eq!(descriptors.len(), 6);
        let with_cmd = agent_tool_descriptors_with_command(true);
        assert_eq!(with_cmd.len(), 7);
        let with_all = agent_tool_descriptors_with_options(true, true);
        assert_eq!(with_all.len(), 8);

        let forbidden = [
            "lsp",
            "tsserver",
            "tsc",
            "diagnostic",
            "vocabtrie",
            "completionmasker",
        ];
        for desc in &with_all {
            let lower_name = desc.name.to_ascii_lowercase();
            let lower_desc = desc.description.to_ascii_lowercase();
            let lower_params = desc.parameters.to_string().to_ascii_lowercase();
            for pat in &forbidden {
                assert!(
                    !lower_name.contains(pat)
                        && !lower_desc.contains(pat)
                        && !lower_params.contains(pat),
                    "agent tool `{}` violated zero-LSP boundary (matched `{pat}`)",
                    desc.name
                );
            }
        }
    }
}

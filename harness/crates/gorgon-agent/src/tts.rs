//! `S*` Execution-Grounded Test-Time Scaling (`#553`).
//!
//! Implements configurable parallel candidate sampling (`N = 4..8`, default `N = 1`
//! single-shot passthrough), isolated temporary workspace cloning with atomic winning-patch
//! apply, prefix-cache / `StateSnapshot` reuse, bounded `2–3` round compiler/test-guided
//! iterative debugging via `gorgon-tools::CommandExecutor`, pairwise distinguishing test
//! synthesis and execution pass matrix evaluation, `MODEL-11` auxiliary critic (`SERVE-6`)
//! scoring with graceful execution-grounded fallback, and structured `TtsTelemetry` JSONL
//! logging.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::join_all;
use gorgon_client::ChatMessage;
use gorgon_tools::{
    write_file, CommandExecutor, CommandRequest, LocalProcessCommandExecutor, WorkspaceRoot,
    WriteRequest,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tempfile::TempDir;

use crate::backend::{AgentModelBackend, BoxFuture, GenerationOptions};
use crate::error::AgentError;
use crate::runtime::{AgentConfig, AgentRunResult, AgentRuntime, JsonlTrajectoryLogger, RunStatus};
use crate::safety::sha256_hex;

/// Hard upper bound on parallel `S*` candidate count.
pub const HARD_MAX_CANDIDATES: usize = 8;
/// Hard upper bound on compiler/test-guided iterative debugging rounds per candidate.
pub const HARD_MAX_DEBUG_ROUNDS: usize = 3;
/// Hard upper bound on synthesized pairwise distinguishing tests.
pub const HARD_MAX_DISTINGUISHING_TESTS: usize = 8;

/// Configuration for `S*` execution-grounded test-time scaling.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtsConfig {
    /// Number of solution candidates to sample (`1` = disabled / single-shot passthrough;
    /// `4..=8` recommended for `S*`).
    pub candidates: usize,
    /// Configured upper cap on candidates (`<= HARD_MAX_CANDIDATES`).
    pub max_candidates: usize,
    /// Maximum iterative compiler/test-guided debugging rounds per candidate (`0..=3`).
    pub max_debug_rounds: usize,
    /// Maximum pairwise distinguishing tests synthesized across surviving candidates.
    pub max_distinguishing_tests: usize,
    /// Hard wall-clock timeout across the entire `S*` task execution.
    pub per_task_timeout: Duration,
    /// Sampling temperature for parallel `S*` candidates (`N > 1`).
    pub candidate_temperature: f64,
    /// Public verification / test command (`argv`) executed inside each candidate's sandbox.
    #[serde(default)]
    pub public_test_cmd: Vec<String>,
    /// Per-invocation timeout for public and distinguishing test commands.
    pub test_timeout: Duration,
    /// Timeout for each `MODEL-11` auxiliary critic scoring call.
    pub critic_timeout: Duration,
    /// Relative weight `[0.0, 1.0]` applied to `MODEL-11` critic scores when available.
    pub critic_weight: f64,
    /// Optional JSONL path where structured [`TtsTelemetry`] records are appended.
    pub transcript_path: Option<PathBuf>,
    /// Opt-in adaptive `N=1 -> N=N` escalation mode (`#601`). When enabled with `candidates > 1`,
    /// Candidate 0 runs alone first and is accepted immediately if `public_test_cmd` passes cleanly
    /// with zero scope/anti-tamper violations; otherwise the remaining `N - 1` candidates are spawned.
    #[serde(default)]
    pub adaptive_escalate: bool,
}

impl Default for TtsConfig {
    fn default() -> Self {
        Self {
            candidates: 1,
            max_candidates: HARD_MAX_CANDIDATES,
            max_debug_rounds: 2,
            max_distinguishing_tests: 4,
            per_task_timeout: Duration::from_secs(300),
            candidate_temperature: 0.7,
            public_test_cmd: Vec::new(),
            test_timeout: Duration::from_secs(30),
            critic_timeout: Duration::from_secs(10),
            critic_weight: 0.35,
            transcript_path: None,
            adaptive_escalate: false,
        }
    }
}

impl TtsConfig {
    /// Validates all `S*` resource caps before spawning any candidate or network request.
    pub fn validate(&self) -> Result<(), AgentError> {
        if self.candidates == 0 {
            return Err(AgentError::InvalidConfig(
                "tts candidates must be >= 1".to_string(),
            ));
        }
        if self.max_candidates == 0 || self.max_candidates > HARD_MAX_CANDIDATES {
            return Err(AgentError::InvalidConfig(format!(
                "tts max_candidates ({}) must be in 1..={HARD_MAX_CANDIDATES}",
                self.max_candidates
            )));
        }
        if self.candidates > self.max_candidates {
            return Err(AgentError::InvalidConfig(format!(
                "tts candidates ({}) exceeds max_candidates cap ({})",
                self.candidates, self.max_candidates
            )));
        }
        if self.max_debug_rounds > HARD_MAX_DEBUG_ROUNDS {
            return Err(AgentError::InvalidConfig(format!(
                "tts max_debug_rounds ({}) exceeds hard cap ({HARD_MAX_DEBUG_ROUNDS})",
                self.max_debug_rounds
            )));
        }
        if self.max_distinguishing_tests > HARD_MAX_DISTINGUISHING_TESTS {
            return Err(AgentError::InvalidConfig(format!(
                "tts max_distinguishing_tests ({}) exceeds hard cap ({HARD_MAX_DISTINGUISHING_TESTS})",
                self.max_distinguishing_tests
            )));
        }
        if self.per_task_timeout.is_zero() {
            return Err(AgentError::InvalidConfig(
                "tts per_task_timeout must be > 0".to_string(),
            ));
        }
        if self.test_timeout.is_zero() {
            return Err(AgentError::InvalidConfig(
                "tts test_timeout must be > 0".to_string(),
            ));
        }
        if !(0.0..=1.0).contains(&self.critic_weight) || !self.critic_weight.is_finite() {
            return Err(AgentError::InvalidConfig(format!(
                "tts critic_weight ({}) must be finite and in 0.0..=1.0",
                self.critic_weight
            )));
        }
        Ok(())
    }
}

/// Request payload sent to a [`CriticScorer`] (`MODEL-11` / `SERVE-6`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CriticRequest {
    pub task_prompt: String,
    pub candidate_index: usize,
    pub patch_summary: String,
    pub public_passed: bool,
    pub distinguishing_passed: usize,
    pub distinguishing_total: usize,
}

/// Async trait abstracting the `MODEL-11` auxiliary critic (`SERVE-6`) seam.
pub trait CriticScorer: Send + Sync {
    /// Returns an optional score in `[0.0, 1.0]` for `req`. Returning `Ok(None)` or `Err(_)`
    /// triggers graceful fallback to execution-grounded ranking.
    fn score<'a>(
        &'a self,
        req: &'a CriticRequest,
    ) -> BoxFuture<'a, Result<Option<f64>, AgentError>>;
}

/// Default no-op critic scorer that always triggers graceful execution-grounded fallback.
#[derive(Debug, Clone, Default)]
pub struct NoopCriticScorer;

impl CriticScorer for NoopCriticScorer {
    fn score<'a>(
        &'a self,
        _req: &'a CriticRequest,
    ) -> BoxFuture<'a, Result<Option<f64>, AgentError>> {
        Box::pin(async { Ok(None) })
    }
}

#[derive(Debug, Deserialize)]
struct CriticScoreResponse {
    score: f64,
}

/// HTTP client for the `MODEL-11` auxiliary critic endpoint (`POST <url>/v1/critic/score`).
#[derive(Debug, Clone)]
pub struct HttpCriticScorer {
    endpoint: String,
    http: reqwest::Client,
    timeout: Duration,
}

impl HttpCriticScorer {
    /// Creates an HTTP critic scorer targeting `base_url` (e.g. `http://127.0.0.1:8081`).
    pub fn new(base_url: impl Into<String>, timeout: Duration) -> Result<Self, AgentError> {
        let trimmed = base_url.into().trim().trim_end_matches('/').to_string();
        if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
            return Err(AgentError::InvalidConfig(format!(
                "invalid critic URL `{trimmed}`: must start with http:// or https://"
            )));
        }
        let http = reqwest::Client::builder()
            .connect_timeout(timeout)
            .build()
            .map_err(|e| {
                AgentError::InvalidConfig(format!("failed to build critic client: {e}"))
            })?;
        Ok(Self {
            endpoint: format!("{trimmed}/v1/critic/score"),
            http,
            timeout,
        })
    }
}

impl CriticScorer for HttpCriticScorer {
    fn score<'a>(
        &'a self,
        req: &'a CriticRequest,
    ) -> BoxFuture<'a, Result<Option<f64>, AgentError>> {
        Box::pin(async move {
            let fut = async {
                let resp = self
                    .http
                    .post(&self.endpoint)
                    .json(req)
                    .send()
                    .await
                    .map_err(|e| AgentError::Benchmark(format!("critic HTTP error: {e}")))?;
                if !resp.status().is_success() {
                    return Err(AgentError::Benchmark(format!(
                        "critic endpoint returned HTTP {}",
                        resp.status().as_u16()
                    )));
                }
                let parsed: CriticScoreResponse = resp
                    .json()
                    .await
                    .map_err(|e| AgentError::Benchmark(format!("invalid critic JSON: {e}")))?;
                if !parsed.score.is_finite() {
                    return Err(AgentError::Benchmark(
                        "critic score is non-finite".to_string(),
                    ));
                }
                Ok(Some(parsed.score.clamp(0.0, 1.0)))
            };
            match tokio::time::timeout(self.timeout, fut).await {
                Ok(res) => res,
                Err(_) => Err(AgentError::Benchmark(format!(
                    "critic request timed out after {:?}",
                    self.timeout
                ))),
            }
        })
    }
}

/// Pairwise distinguishing test synthesized to separate surviving candidates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistinguishingTest {
    pub name: String,
    pub cmd: Vec<String>,
    pub pair: (usize, usize),
}

/// Per-candidate execution and scoring record included in [`TtsTelemetry`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtsCandidateSummary {
    pub candidate_index: usize,
    pub status: RunStatus,
    pub debug_rounds: usize,
    pub public_passed: bool,
    pub distinguishing_passed: usize,
    pub distinguishing_total: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub critic_score: Option<f64>,
    pub diff_bytes: usize,
    pub patch_fingerprint: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub wall_s: f64,
}

/// Structured audit telemetry emitted for every `S*` test-time scaling run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtsTelemetry {
    pub candidate_count: usize,
    #[serde(default)]
    pub escalated: bool,
    #[serde(default)]
    pub candidates_executed: usize,
    #[serde(default)]
    pub debug_rounds_used: usize,
    pub max_candidates_cap: usize,
    pub max_debug_rounds_cap: usize,
    pub per_task_timeout_secs: u64,
    pub prefix_reused: bool,
    pub survivor_indices: Vec<usize>,
    pub distinguishing_test_names: Vec<String>,
    /// `survivors.len() × distinguishing_tests.len()` boolean pass matrix.
    pub distinguishing_pass_matrix: Vec<Vec<bool>>,
    pub critic_scores: Vec<Option<f64>>,
    pub critic_fallback_used: bool,
    pub selected_candidate_index: usize,
    pub total_prompt_tokens: usize,
    pub total_completion_tokens: usize,
    pub total_tokens: usize,
    pub total_wall_s: f64,
    pub timed_out: bool,
    pub candidates: Vec<TtsCandidateSummary>,
}

/// Complete result returned by [`TtsOrchestrator`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtsRunResult {
    pub selected_run: AgentRunResult,
    pub telemetry: TtsTelemetry,
    pub applied_files: Vec<String>,
}

/// Workspace file patch captured from an isolated candidate clone.
#[derive(Debug, Clone)]
struct CandidatePatch {
    modified_files: BTreeMap<String, Vec<u8>>,
    diff_bytes: usize,
    fingerprint: String,
}

struct EvaluatedCandidate {
    index: usize,
    run: AgentRunResult,
    debug_rounds: usize,
    public_passed: bool,
    patch: CandidatePatch,
    temp_dir: TempDir,
    wall_s: f64,
}

const SKIPPED_CLONE_DIRS: &[&str] = &[".git", "target", "node_modules", ".venv", "__pycache__"];

fn clone_workspace_to_temp(base: &Path) -> Result<TempDir, AgentError> {
    let temp = TempDir::new()?;
    copy_dir_recursive(base, temp.path())?;
    Ok(temp)
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), AgentError> {
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let name_str = file_name.to_string_lossy();
        let file_type = entry.file_type()?;
        if file_type.is_dir() && SKIPPED_CLONE_DIRS.contains(&name_str.as_ref()) {
            continue;
        }
        let src_path = entry.path();
        let dst_path = dst.join(&file_name);
        if file_type.is_dir() {
            fs::create_dir_all(&dst_path)?;
            copy_dir_recursive(&src_path, &dst_path)?;
        } else if file_type.is_file() {
            fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

fn collect_files_map(root: &Path) -> Result<BTreeMap<String, Vec<u8>>, AgentError> {
    let mut out = BTreeMap::new();
    collect_files_inner(root, root, &mut out)?;
    Ok(out)
}

fn collect_files_inner(
    root: &Path,
    dir: &Path,
    out: &mut BTreeMap<String, Vec<u8>>,
) -> Result<(), AgentError> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let name_str = file_name.to_string_lossy();
        let file_type = entry.file_type()?;
        if file_type.is_dir() && SKIPPED_CLONE_DIRS.contains(&name_str.as_ref()) {
            continue;
        }
        let path = entry.path();
        if file_type.is_dir() {
            collect_files_inner(root, &path, out)?;
        } else if file_type.is_file() {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            out.insert(rel, fs::read(&path)?);
        }
    }
    Ok(())
}

fn collect_workspace_patch(
    base: &Path,
    candidate_dir: &Path,
) -> Result<CandidatePatch, AgentError> {
    let base_files = collect_files_map(base)?;
    let cand_files = collect_files_map(candidate_dir)?;
    let mut modified_files = BTreeMap::new();
    let mut diff_bytes = 0usize;
    let mut fingerprint_buf = Vec::new();

    for (rel, bytes) in cand_files {
        let changed = match base_files.get(&rel) {
            Some(orig) => orig != &bytes,
            None => true,
        };
        if changed {
            diff_bytes += bytes.len();
            fingerprint_buf.extend_from_slice(rel.as_bytes());
            fingerprint_buf.push(0);
            fingerprint_buf.extend_from_slice(&bytes);
            fingerprint_buf.push(0);
            modified_files.insert(rel, bytes);
        }
    }

    Ok(CandidatePatch {
        modified_files,
        diff_bytes,
        fingerprint: sha256_hex(&fingerprint_buf),
    })
}

fn format_patch_summary(patch: &CandidatePatch) -> String {
    if patch.modified_files.is_empty() {
        return "(no workspace changes)".to_string();
    }
    let mut out = String::new();
    for (path, bytes) in &patch.modified_files {
        let text = String::from_utf8_lossy(bytes);
        let snippet: String = text.chars().take(600).collect();
        out.push_str(&format!("--- {path} ---\n{snippet}\n"));
    }
    out
}

fn apply_patch_atomically(
    workspace: &WorkspaceRoot,
    patch: &CandidatePatch,
) -> Result<Vec<String>, AgentError> {
    let mut applied = Vec::with_capacity(patch.modified_files.len());
    for (rel, bytes) in &patch.modified_files {
        let content = String::from_utf8_lossy(bytes).into_owned();
        write_file(
            workspace,
            &WriteRequest {
                path: rel.clone(),
                content,
                create_dirs: true,
            },
        )?;
        applied.push(rel.clone());
    }
    Ok(applied)
}

fn parse_synthesized_tests(raw: &str, pair: (usize, usize)) -> Vec<DistinguishingTest> {
    let trimmed = raw.trim();
    // Extract first JSON object from response (handles markdown code fences or prose).
    let json_slice = if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if start <= end {
            &trimmed[start..=end]
        } else {
            trimmed
        }
    } else {
        trimmed
    };

    let Ok(val) = serde_json::from_str::<Value>(json_slice) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    if let Some(arr) = val.get("distinguishing_tests").and_then(Value::as_array) {
        for (idx, item) in arr.iter().enumerate() {
            if let Some(cmd) = extract_cmd_array(item.get("cmd")) {
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("dist_{}_{}_{idx}", pair.0, pair.1));
                out.push(DistinguishingTest { name, cmd, pair });
            }
        }
    } else if let Some(cmd) = extract_cmd_array(val.get("cmd")) {
        let name = val
            .get("name")
            .and_then(Value::as_str)
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("dist_{}_{}", pair.0, pair.1));
        out.push(DistinguishingTest { name, cmd, pair });
    }
    out
}

fn extract_cmd_array(val: Option<&Value>) -> Option<Vec<String>> {
    let arr = val?.as_array()?;
    let cmd: Vec<String> = arr
        .iter()
        .filter_map(|v| v.as_str().map(ToString::to_string))
        .collect();
    if cmd.is_empty() {
        None
    } else {
        Some(cmd)
    }
}

/// Orchestrator for `S*` execution-grounded test-time scaling.
pub struct TtsOrchestrator {
    agent_config: AgentConfig,
    tts_config: TtsConfig,
    executor: Arc<dyn CommandExecutor>,
    critic: Arc<dyn CriticScorer>,
}

impl fmt::Debug for TtsOrchestrator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TtsOrchestrator")
            .field("agent_config", &self.agent_config)
            .field("tts_config", &self.tts_config)
            .finish()
    }
}

impl TtsOrchestrator {
    /// Creates a new `S*` orchestrator after validating `tts_config` caps.
    pub fn new(
        agent_config: AgentConfig,
        tts_config: TtsConfig,
        executor: Option<Arc<dyn CommandExecutor>>,
        critic: Option<Arc<dyn CriticScorer>>,
    ) -> Result<Self, AgentError> {
        tts_config.validate()?;
        let exec = executor
            .or_else(|| agent_config.command_executor.clone())
            .unwrap_or_else(|| Arc::new(LocalProcessCommandExecutor::new()));
        let crit: Arc<dyn CriticScorer> = critic.unwrap_or_else(|| Arc::new(NoopCriticScorer));
        Ok(Self {
            agent_config,
            tts_config,
            executor: exec,
            critic: crit,
        })
    }

    /// Executes `S*` test-time scaling with parallel candidate sampling (suitable for
    /// `gorgon-serve`'s shared `PrefixStateCache`, OpenAI-compatible servers, and tests).
    ///
    /// When `tts_config.candidates == 1`, delegates directly to single-shot [`AgentRuntime::run`]
    /// with zero cloning or critic overhead.
    pub async fn run_parallel<F>(
        &self,
        task_prompt: &str,
        workspace: WorkspaceRoot,
        backend_factory: F,
    ) -> Result<TtsRunResult, AgentError>
    where
        F: Fn(usize) -> Result<Box<dyn AgentModelBackend>, AgentError> + Send + Sync,
    {
        self.tts_config.validate()?;
        let started = Instant::now();

        // N = 1 single-shot passthrough: zero cloning, zero distinguishing tests, zero critic overhead.
        if self.tts_config.candidates == 1 {
            let mut backend = backend_factory(0)?;
            let runtime = AgentRuntime::new(self.agent_config.clone());
            let run_res = runtime.run(task_prompt, workspace, backend.as_mut()).await;
            let _ = backend.close().await;
            let run = run_res?;
            return self.build_single_shot_result(run, started);
        }

        let deadline = started + self.tts_config.per_task_timeout;
        let base_root = workspace.root().to_path_buf();
        let n = self.tts_config.candidates;

        // Adaptive N=1 -> N=N escalation mode (#601): run Candidate 0 alone first.
        if self.tts_config.adaptive_escalate {
            let mut evaluated = Vec::with_capacity(n);
            let mut first_infra_err: Option<AgentError> = None;
            let mut infra_err_count = 0usize;

            let cand0_res = match backend_factory(0) {
                Ok(backend0) => {
                    Self::evaluate_single_candidate(
                        0,
                        &base_root,
                        task_prompt,
                        backend0,
                        self.candidate_agent_config(deadline),
                        self.tts_config.clone(),
                        Arc::clone(&self.executor),
                        deadline,
                    )
                    .await
                }
                Err(err) => Err(err),
            };

            match cand0_res {
                Ok(cand0) => {
                    if self.can_fast_path_accept(&cand0) {
                        return self
                            .build_adaptive_fast_path_result(&workspace, cand0, false, started);
                    }
                    evaluated.push(cand0);
                }
                Err(err) => {
                    infra_err_count += 1;
                    let failed = Self::failed_candidate(0, &err)?;
                    first_infra_err = Some(err);
                    evaluated.push(failed);
                }
            }

            // Escalate to remaining N - 1 isolated candidates within the shared deadline.
            if Instant::now() < deadline && n > 1 {
                let mut rest_futs = Vec::with_capacity(n - 1);
                for idx in 1..n {
                    let backend_res = backend_factory(idx);
                    let base_ref = base_root.clone();
                    let prompt_owned = task_prompt.to_string();
                    let exec = Arc::clone(&self.executor);
                    let agent_cfg = self.candidate_agent_config(deadline);
                    let tts_cfg = self.tts_config.clone();

                    rest_futs.push(async move {
                        let backend = match backend_res {
                            Ok(b) => b,
                            Err(err) => return (idx, Err(err)),
                        };
                        let res = Self::evaluate_single_candidate(
                            idx,
                            &base_ref,
                            &prompt_owned,
                            backend,
                            agent_cfg,
                            tts_cfg,
                            exec,
                            deadline,
                        )
                        .await;
                        (idx, res)
                    });
                }

                for (idx, res) in join_all(rest_futs).await {
                    match res {
                        Ok(cand) => evaluated.push(cand),
                        Err(err) => {
                            infra_err_count += 1;
                            let failed = Self::failed_candidate(idx, &err)?;
                            if first_infra_err.is_none() {
                                first_infra_err = Some(err);
                            }
                            evaluated.push(failed);
                        }
                    }
                }
            }

            if infra_err_count == evaluated.len() {
                return Err(
                    first_infra_err.expect("all candidates failed with infrastructure errors")
                );
            }

            let escalated = evaluated.len() > 1;
            return self
                .finalize_selection(
                    task_prompt,
                    &workspace,
                    evaluated,
                    &backend_factory,
                    true,
                    escalated,
                    started,
                    deadline,
                )
                .await;
        }

        // Spawn N isolated parallel candidate tasks sharing identical rendered prompt prefixes.
        let mut candidate_futs = Vec::with_capacity(n);
        for idx in 0..n {
            let backend_res = backend_factory(idx);
            let base_ref = base_root.clone();
            let prompt_owned = task_prompt.to_string();
            let exec = Arc::clone(&self.executor);
            let agent_cfg = self.candidate_agent_config(deadline);
            let tts_cfg = self.tts_config.clone();

            candidate_futs.push(async move {
                let backend = match backend_res {
                    Ok(b) => b,
                    Err(err) => return (idx, Err(err)),
                };
                let res = Self::evaluate_single_candidate(
                    idx,
                    &base_ref,
                    &prompt_owned,
                    backend,
                    agent_cfg,
                    tts_cfg,
                    exec,
                    deadline,
                )
                .await;
                (idx, res)
            });
        }

        let evaluated_results = join_all(candidate_futs).await;
        let mut evaluated = Vec::with_capacity(n);
        let mut first_infra_err: Option<AgentError> = None;
        let mut infra_err_count = 0usize;
        for (idx, res) in evaluated_results {
            match res {
                Ok(cand) => evaluated.push(cand),
                Err(err) => {
                    infra_err_count += 1;
                    let failed = Self::failed_candidate(idx, &err)?;
                    if first_infra_err.is_none() {
                        first_infra_err = Some(err);
                    }
                    evaluated.push(failed);
                }
            }
        }
        if infra_err_count == n {
            return Err(first_infra_err.expect("all candidates failed with infrastructure errors"));
        }

        self.finalize_selection(
            task_prompt,
            &workspace,
            evaluated,
            &backend_factory,
            true,
            false,
            started,
            deadline,
        )
        .await
    }

    /// Executes `S*` test-time scaling over a single stateful backend supporting O(1)
    /// `snapshot()` / `rewind()`, capturing a base prefix snapshot before branching each candidate.
    pub async fn run_stateful(
        &self,
        task_prompt: &str,
        workspace: WorkspaceRoot,
        backend: &mut dyn AgentModelBackend,
    ) -> Result<TtsRunResult, AgentError> {
        self.tts_config.validate()?;
        let started = Instant::now();

        if self.tts_config.candidates == 1 {
            let runtime = AgentRuntime::new(self.agent_config.clone());
            let run = runtime.run(task_prompt, workspace, backend).await?;
            return self.build_single_shot_result(run, started);
        }

        let deadline = started + self.tts_config.per_task_timeout;
        let base_root = workspace.root().to_path_buf();
        let n = self.tts_config.candidates;

        let base_snap = if backend.supports_rewind() {
            Some(backend.snapshot().await?)
        } else {
            None
        };

        let mut evaluated = Vec::with_capacity(n);
        for idx in 0..n {
            if idx > 0 && Instant::now() >= deadline {
                break;
            }
            if let Some(snap_id) = base_snap {
                backend.rewind(snap_id).await?;
            }
            let cand_start = Instant::now();
            let temp_dir = clone_workspace_to_temp(&base_root)?;
            let cand_ws = WorkspaceRoot::new(temp_dir.path())?;
            let mut cand_cfg = self.candidate_agent_config(deadline);
            cand_cfg.close_backend_on_timeout = false;
            let runtime = AgentRuntime::new(cand_cfg);

            let mut run = runtime.run(task_prompt, cand_ws.clone(), backend).await?;
            let (public_passed, debug_rounds) = Self::run_debug_rounds(
                &self.tts_config,
                &self.executor,
                &cand_ws,
                &runtime,
                backend,
                &mut run,
                deadline,
            )
            .await?;

            let patch = collect_workspace_patch(&base_root, temp_dir.path())?;
            let cand = EvaluatedCandidate {
                index: idx,
                run,
                debug_rounds,
                public_passed,
                patch,
                temp_dir,
                wall_s: cand_start.elapsed().as_secs_f64(),
            };
            if idx == 0 && self.tts_config.adaptive_escalate && self.can_fast_path_accept(&cand) {
                return self.build_adaptive_fast_path_result(
                    &workspace,
                    cand,
                    base_snap.is_some(),
                    started,
                );
            }
            evaluated.push(cand);
        }

        // For stateful single-session mode, use the rewound backend for distinguishing synthesis if needed.
        let mut synth_tests = Vec::new();
        let survivors: Vec<usize> = evaluated
            .iter()
            .filter(|c| c.public_passed)
            .map(|c| c.index)
            .collect();
        let distinct_pairs = Self::distinct_survivor_pairs(&evaluated, &survivors);
        if !distinct_pairs.is_empty() && Instant::now() < deadline {
            for (i, j) in distinct_pairs
                .into_iter()
                .take(self.tts_config.max_distinguishing_tests)
            {
                if let Some(snap_id) = base_snap {
                    let _ = backend.rewind(snap_id).await;
                }
                let prompt = Self::distinguishing_prompt(
                    task_prompt,
                    &evaluated[i].patch,
                    &evaluated[j].patch,
                );
                let msgs = vec![ChatMessage {
                    role: "user".to_string(),
                    content: prompt.clone(),
                }];
                let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                if let Ok(Ok(out)) = tokio::time::timeout(
                    rem,
                    backend.generate_turn(
                        &msgs,
                        &prompt,
                        GenerationOptions {
                            max_new_tokens: 256,
                            temperature: Some(0.0),
                            ..Default::default()
                        },
                    ),
                )
                .await
                {
                    synth_tests.extend(parse_synthesized_tests(&out.raw_text, (i, j)));
                }
            }
            synth_tests.truncate(self.tts_config.max_distinguishing_tests);
        }

        let escalated = self.tts_config.adaptive_escalate && evaluated.len() > 1;
        self.score_and_select(
            task_prompt,
            &workspace,
            evaluated,
            synth_tests,
            base_snap.is_some(),
            escalated,
            started,
            deadline,
        )
        .await
    }

    fn can_fast_path_accept(&self, cand: &EvaluatedCandidate) -> bool {
        !self.tts_config.public_test_cmd.is_empty()
            && cand.public_passed
            && cand.run.telemetry.scope_violations == 0
            && cand.run.telemetry.test_tamper_violations == 0
    }

    fn build_adaptive_fast_path_result(
        &self,
        workspace: &WorkspaceRoot,
        cand: EvaluatedCandidate,
        prefix_reused: bool,
        started: Instant,
    ) -> Result<TtsRunResult, AgentError> {
        let applied_files = apply_patch_atomically(workspace, &cand.patch)?;
        let summary = TtsCandidateSummary {
            candidate_index: 0,
            status: cand.run.status,
            debug_rounds: cand.debug_rounds,
            public_passed: cand.public_passed,
            distinguishing_passed: 0,
            distinguishing_total: 0,
            critic_score: None,
            diff_bytes: cand.patch.diff_bytes,
            patch_fingerprint: cand.patch.fingerprint.clone(),
            prompt_tokens: cand.run.telemetry.total_prompt_tokens,
            completion_tokens: cand.run.telemetry.total_completion_tokens,
            total_tokens: cand.run.telemetry.total_tokens,
            wall_s: cand.wall_s,
        };
        let telemetry = TtsTelemetry {
            candidate_count: self.tts_config.candidates,
            escalated: false,
            candidates_executed: 1,
            debug_rounds_used: cand.debug_rounds,
            max_candidates_cap: self.tts_config.max_candidates,
            max_debug_rounds_cap: self.tts_config.max_debug_rounds,
            per_task_timeout_secs: self.tts_config.per_task_timeout.as_secs(),
            prefix_reused,
            survivor_indices: vec![0],
            distinguishing_test_names: Vec::new(),
            distinguishing_pass_matrix: Vec::new(),
            critic_scores: vec![None],
            critic_fallback_used: true,
            selected_candidate_index: 0,
            total_prompt_tokens: cand.run.telemetry.total_prompt_tokens,
            total_completion_tokens: cand.run.telemetry.total_completion_tokens,
            total_tokens: cand.run.telemetry.total_tokens,
            total_wall_s: started.elapsed().as_secs_f64(),
            timed_out: false,
            candidates: vec![summary],
        };
        if let Some(path) = &self.tts_config.transcript_path {
            let logger = JsonlTrajectoryLogger::new(path)?;
            logger.log_record(&telemetry)?;
        }
        Ok(TtsRunResult {
            selected_run: cand.run,
            telemetry,
            applied_files,
        })
    }

    fn failed_candidate(index: usize, err: &AgentError) -> Result<EvaluatedCandidate, AgentError> {
        let temp_dir = TempDir::new()?;
        let patch = CandidatePatch {
            modified_files: BTreeMap::new(),
            diff_bytes: 0,
            fingerprint: sha256_hex(&[]),
        };
        let run = AgentRunResult {
            status: RunStatus::MaxTurnsExceeded,
            final_response: String::new(),
            failure_reason: Some(format!("candidate infrastructure error: {err}")),
            turns: Vec::new(),
            telemetry: crate::runtime::TrajectoryTelemetry::default(),
            compaction_reports: Vec::new(),
            plan_completed: false,
            plan_items: Vec::new(),
            touched_files: Vec::new(),
            rewind_snapshot_ids: Vec::new(),
        };
        Ok(EvaluatedCandidate {
            index,
            run,
            debug_rounds: 0,
            public_passed: false,
            patch,
            temp_dir,
            wall_s: 0.0,
        })
    }

    fn candidate_agent_config(&self, deadline: Instant) -> AgentConfig {
        let mut cfg = self.agent_config.clone();
        cfg.temperature = Some(self.tts_config.candidate_temperature);
        cfg.command_executor = Some(Arc::clone(&self.executor));
        if let Some(rem) = deadline.checked_duration_since(Instant::now()) {
            cfg.run_timeout = Some(match cfg.run_timeout {
                Some(existing) => existing.min(rem),
                None => rem,
            });
        } else {
            cfg.run_timeout = Some(Duration::from_millis(1));
        }
        cfg
    }

    #[allow(clippy::too_many_arguments)]
    async fn evaluate_single_candidate(
        index: usize,
        base_root: &Path,
        task_prompt: &str,
        mut backend: Box<dyn AgentModelBackend>,
        agent_cfg: AgentConfig,
        tts_cfg: TtsConfig,
        executor: Arc<dyn CommandExecutor>,
        deadline: Instant,
    ) -> Result<EvaluatedCandidate, AgentError> {
        let cand_start = Instant::now();
        let temp_dir = clone_workspace_to_temp(base_root)?;
        let cand_ws = WorkspaceRoot::new(temp_dir.path())?;
        let runtime = AgentRuntime::new(agent_cfg);

        let run_res = runtime
            .run(task_prompt, cand_ws.clone(), backend.as_mut())
            .await;
        let mut run = match run_res {
            Ok(r) => r,
            Err(err) => {
                let _ = backend.close().await;
                return Err(err);
            }
        };

        let debug_res = Self::run_debug_rounds(
            &tts_cfg,
            &executor,
            &cand_ws,
            &runtime,
            backend.as_mut(),
            &mut run,
            deadline,
        )
        .await;
        let _ = backend.close().await;
        let (public_passed, debug_rounds) = debug_res?;

        let patch = collect_workspace_patch(base_root, temp_dir.path())?;
        Ok(EvaluatedCandidate {
            index,
            run,
            debug_rounds,
            public_passed,
            patch,
            temp_dir,
            wall_s: cand_start.elapsed().as_secs_f64(),
        })
    }

    async fn run_debug_rounds(
        tts_cfg: &TtsConfig,
        executor: &Arc<dyn CommandExecutor>,
        cand_ws: &WorkspaceRoot,
        runtime: &AgentRuntime,
        backend: &mut dyn AgentModelBackend,
        run: &mut AgentRunResult,
        deadline: Instant,
    ) -> Result<(bool, usize), AgentError> {
        if tts_cfg.public_test_cmd.is_empty() {
            let passed = matches!(
                run.status,
                RunStatus::Completed | RunStatus::ExitGateCompleted
            );
            return Ok((passed, 0));
        }

        let mut debug_rounds = 0usize;
        loop {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                run.status = RunStatus::TimedOut;
                run.failure_reason = Some("S* per_task_timeout reached during testing".to_string());
                return Ok((false, debug_rounds));
            };
            let req = CommandRequest::new(tts_cfg.public_test_cmd.clone())
                .with_timeout(tts_cfg.test_timeout.min(rem));
            let test_out = executor.exec(cand_ws, &req).await;
            let (passed, diag) = match test_out {
                Ok(out) if out.exit_code == 0 => (true, String::new()),
                Ok(out) => (
                    false,
                    format!(
                        "exit_code={}\nstdout:\n{}\nstderr:\n{}",
                        out.exit_code, out.stdout, out.stderr
                    ),
                ),
                Err(err) => (false, format!("command error: {err}")),
            };

            if passed {
                return Ok((true, debug_rounds));
            }
            if debug_rounds >= tts_cfg.max_debug_rounds {
                return Ok((false, debug_rounds));
            }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                run.status = RunStatus::TimedOut;
                run.failure_reason =
                    Some("S* per_task_timeout reached before next debug round".to_string());
                return Ok((false, debug_rounds));
            };

            debug_rounds += 1;
            let repair_prompt = format!(
                "Public verification failed (debug round {debug_rounds}/{}).\nDiagnostics:\n{diag}\n\nInspect the failure and fix the workspace files.",
                tts_cfg.max_debug_rounds
            );
            let repair_run = match tokio::time::timeout(
                rem,
                runtime.run(&repair_prompt, cand_ws.clone(), backend),
            )
            .await
            {
                Ok(res) => res?,
                Err(_) => {
                    run.status = RunStatus::TimedOut;
                    run.failure_reason = Some(
                        "S* per_task_timeout reached during iterative debug round".to_string(),
                    );
                    return Ok((false, debug_rounds));
                }
            };
            run.telemetry.total_turns += repair_run.telemetry.total_turns;
            run.telemetry.total_prompt_tokens += repair_run.telemetry.total_prompt_tokens;
            run.telemetry.total_completion_tokens += repair_run.telemetry.total_completion_tokens;
            run.telemetry.total_tokens += repair_run.telemetry.total_tokens;
            run.telemetry.scope_violations += repair_run.telemetry.scope_violations;
            run.telemetry.test_tamper_violations += repair_run.telemetry.test_tamper_violations;
            for f in &repair_run.touched_files {
                if !run.touched_files.contains(f) {
                    run.touched_files.push(f.clone());
                }
            }
            run.telemetry.touched_files = run.touched_files.clone();
            run.telemetry
                .failure_counts
                .merge(&repair_run.telemetry.failure_counts);
            run.turns.extend(repair_run.turns);
            run.status = repair_run.status;
            if !repair_run.final_response.is_empty() {
                run.final_response = repair_run.final_response;
            }
        }
    }

    fn distinct_survivor_pairs(
        evaluated: &[EvaluatedCandidate],
        survivors: &[usize],
    ) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        let mut seen_fps = BTreeSet::new();
        let mut representatives = Vec::new();
        for &idx in survivors {
            if seen_fps.insert(evaluated[idx].patch.fingerprint.clone()) {
                representatives.push(idx);
            }
        }
        for a in 0..representatives.len() {
            for b in (a + 1)..representatives.len() {
                pairs.push((representatives[a], representatives[b]));
            }
        }
        pairs
    }

    fn distinguishing_prompt(
        task_prompt: &str,
        patch_a: &CandidatePatch,
        patch_b: &CandidatePatch,
    ) -> String {
        format!(
            "Task:\n{task_prompt}\n\nTwo candidate patches both passed public tests but differ.\n\
             Candidate A patch:\n{}\n\
             Candidate B patch:\n{}\n\n\
             Synthesize a distinguishing test command that separates the correct general fix from a buggy shortcut.\n\
             Respond with JSON: {{\"distinguishing_tests\":[{{\"name\":\"edge_case\",\"cmd\":[\"...\"]}}]}}",
            format_patch_summary(patch_a),
            format_patch_summary(patch_b)
        )
    }

    #[allow(clippy::too_many_arguments)]
    async fn finalize_selection<F>(
        &self,
        task_prompt: &str,
        workspace: &WorkspaceRoot,
        evaluated: Vec<EvaluatedCandidate>,
        backend_factory: &F,
        prefix_reused: bool,
        escalated: bool,
        started: Instant,
        deadline: Instant,
    ) -> Result<TtsRunResult, AgentError>
    where
        F: Fn(usize) -> Result<Box<dyn AgentModelBackend>, AgentError> + Send + Sync,
    {
        let survivors: Vec<usize> = evaluated
            .iter()
            .filter(|c| c.public_passed)
            .map(|c| c.index)
            .collect();
        let distinct_pairs = Self::distinct_survivor_pairs(&evaluated, &survivors);

        let mut synth_tests = Vec::new();
        if !distinct_pairs.is_empty()
            && self.tts_config.max_distinguishing_tests > 0
            && Instant::now() < deadline
        {
            for (i, j) in distinct_pairs
                .into_iter()
                .take(self.tts_config.max_distinguishing_tests)
            {
                if Instant::now() >= deadline {
                    break;
                }
                if let Ok(mut synth_backend) = backend_factory(usize::MAX) {
                    let prompt = Self::distinguishing_prompt(
                        task_prompt,
                        &evaluated[i].patch,
                        &evaluated[j].patch,
                    );
                    let msgs = vec![ChatMessage {
                        role: "user".to_string(),
                        content: prompt.clone(),
                    }];
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                        let _ = synth_backend.close().await;
                        break;
                    };
                    if let Ok(Ok(out)) = tokio::time::timeout(
                        rem,
                        synth_backend.generate_turn(
                            &msgs,
                            &prompt,
                            GenerationOptions {
                                max_new_tokens: 256,
                                temperature: Some(0.0),
                                ..Default::default()
                            },
                        ),
                    )
                    .await
                    {
                        synth_tests.extend(parse_synthesized_tests(&out.raw_text, (i, j)));
                    }
                    let _ = synth_backend.close().await;
                }
            }
            synth_tests.truncate(self.tts_config.max_distinguishing_tests);
        }

        self.score_and_select(
            task_prompt,
            workspace,
            evaluated,
            synth_tests,
            prefix_reused,
            escalated,
            started,
            deadline,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn score_and_select(
        &self,
        task_prompt: &str,
        workspace: &WorkspaceRoot,
        mut evaluated: Vec<EvaluatedCandidate>,
        synth_tests: Vec<DistinguishingTest>,
        prefix_reused: bool,
        escalated: bool,
        started: Instant,
        deadline: Instant,
    ) -> Result<TtsRunResult, AgentError> {
        let survivors: Vec<usize> = evaluated
            .iter()
            .filter(|c| c.public_passed)
            .map(|c| c.index)
            .collect();

        // Execute distinguishing tests across surviving candidates -> survivors × tests pass matrix.
        let mut distinguishing_pass_matrix: Vec<Vec<bool>> = Vec::with_capacity(survivors.len());
        let mut dist_pass_counts: BTreeMap<usize, usize> = BTreeMap::new();

        if !synth_tests.is_empty() && !survivors.is_empty() {
            for &cand_idx in &survivors {
                let cand_ws = WorkspaceRoot::new(evaluated[cand_idx].temp_dir.path())?;
                let mut row = Vec::with_capacity(synth_tests.len());
                for test in &synth_tests {
                    let passed = match deadline.checked_duration_since(Instant::now()) {
                        Some(rem) if !rem.is_zero() => {
                            let req = CommandRequest::new(test.cmd.clone())
                                .with_timeout(self.tts_config.test_timeout.min(rem));
                            matches!(self.executor.exec(&cand_ws, &req).await, Ok(o) if o.exit_code == 0)
                        }
                        _ => false,
                    };
                    row.push(passed);
                }
                let passed_count = row.iter().filter(|&&b| b).count();
                dist_pass_counts.insert(cand_idx, passed_count);
                distinguishing_pass_matrix.push(row);
            }
        }

        // Score candidates with MODEL-11 auxiliary critic (graceful fallback if unavailable/timeout/None).
        let mut critic_scores: Vec<Option<f64>> = vec![None; evaluated.len()];
        let mut critic_fallback_used = false;
        let indices_to_score: Vec<usize> = if !survivors.is_empty() {
            survivors.clone()
        } else {
            (0..evaluated.len()).collect()
        };

        for idx in indices_to_score {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                critic_fallback_used = true;
                break;
            };
            let req = CriticRequest {
                task_prompt: task_prompt.to_string(),
                candidate_index: idx,
                patch_summary: format_patch_summary(&evaluated[idx].patch),
                public_passed: evaluated[idx].public_passed,
                distinguishing_passed: dist_pass_counts.get(&idx).copied().unwrap_or(0),
                distinguishing_total: synth_tests.len(),
            };
            let call_timeout = self.tts_config.critic_timeout.min(rem);
            match tokio::time::timeout(call_timeout, self.critic.score(&req)).await {
                Ok(Ok(Some(score))) if score.is_finite() => {
                    critic_scores[idx] = Some(score.clamp(0.0, 1.0));
                }
                Ok(Ok(Some(_))) | Ok(Ok(None)) | Ok(Err(_)) | Err(_) => {
                    critic_fallback_used = true;
                }
            }
        }

        // Deterministic execution-grounded ranking + MODEL-11 critic tie-breaking.
        let mut ranked_indices: Vec<usize> = (0..evaluated.len()).collect();
        ranked_indices.sort_by(|&a, &b| {
            let ca = &evaluated[a];
            let cb = &evaluated[b];
            let ca_clean = ca.run.telemetry.scope_violations == 0
                && ca.run.telemetry.test_tamper_violations == 0;
            let cb_clean = cb.run.telemetry.scope_violations == 0
                && cb.run.telemetry.test_tamper_violations == 0;
            let da = dist_pass_counts.get(&a).copied().unwrap_or(0);
            let db = dist_pass_counts.get(&b).copied().unwrap_or(0);

            // 1. Public test pass DESC
            cb.public_passed
                .cmp(&ca.public_passed)
                // 2. Zero scope/test-tamper violations DESC (clean candidates beat tainted)
                .then_with(|| cb_clean.cmp(&ca_clean))
                // 3. Distinguishing test pass count DESC
                .then_with(|| db.cmp(&da))
                // 4. MODEL-11 critic score DESC (when critic succeeded without fallback)
                .then_with(|| {
                    if !critic_fallback_used {
                        let sa = critic_scores[a].unwrap_or(0.0);
                        let sb = critic_scores[b].unwrap_or(0.0);
                        sb.total_cmp(&sa)
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                // 5. Clean diff size ASC (smaller focused patch wins ties)
                .then_with(|| ca.patch.diff_bytes.cmp(&cb.patch.diff_bytes))
                // 6. Total tokens ASC
                .then_with(|| {
                    ca.run
                        .telemetry
                        .total_tokens
                        .cmp(&cb.run.telemetry.total_tokens)
                })
                // 7. Candidate index ASC for full determinism
                .then_with(|| ca.index.cmp(&cb.index))
        });

        let selected_idx = ranked_indices[0];
        let applied_files = if evaluated[selected_idx].public_passed {
            apply_patch_atomically(workspace, &evaluated[selected_idx].patch)?
        } else {
            Vec::new()
        };

        let total_prompt_tokens: usize = evaluated
            .iter()
            .map(|c| c.run.telemetry.total_prompt_tokens)
            .sum();
        let total_completion_tokens: usize = evaluated
            .iter()
            .map(|c| c.run.telemetry.total_completion_tokens)
            .sum();
        let total_tokens: usize = evaluated.iter().map(|c| c.run.telemetry.total_tokens).sum();
        let timed_out = Instant::now() >= deadline
            || evaluated
                .iter()
                .all(|c| c.run.status == RunStatus::TimedOut);

        let candidate_summaries: Vec<TtsCandidateSummary> = evaluated
            .iter()
            .map(|c| TtsCandidateSummary {
                candidate_index: c.index,
                status: c.run.status,
                debug_rounds: c.debug_rounds,
                public_passed: c.public_passed,
                distinguishing_passed: dist_pass_counts.get(&c.index).copied().unwrap_or(0),
                distinguishing_total: synth_tests.len(),
                critic_score: critic_scores[c.index],
                diff_bytes: c.patch.diff_bytes,
                patch_fingerprint: c.patch.fingerprint.clone(),
                prompt_tokens: c.run.telemetry.total_prompt_tokens,
                completion_tokens: c.run.telemetry.total_completion_tokens,
                total_tokens: c.run.telemetry.total_tokens,
                wall_s: c.wall_s,
            })
            .collect();

        let debug_rounds_used: usize = evaluated.iter().map(|c| c.debug_rounds).sum();
        let telemetry = TtsTelemetry {
            candidate_count: self.tts_config.candidates,
            escalated,
            candidates_executed: evaluated.len(),
            debug_rounds_used,
            max_candidates_cap: self.tts_config.max_candidates,
            max_debug_rounds_cap: self.tts_config.max_debug_rounds,
            per_task_timeout_secs: self.tts_config.per_task_timeout.as_secs(),
            prefix_reused,
            survivor_indices: survivors,
            distinguishing_test_names: synth_tests.into_iter().map(|t| t.name).collect(),
            distinguishing_pass_matrix,
            critic_scores,
            critic_fallback_used,
            selected_candidate_index: selected_idx,
            total_prompt_tokens,
            total_completion_tokens,
            total_tokens,
            total_wall_s: started.elapsed().as_secs_f64(),
            timed_out,
            candidates: candidate_summaries,
        };

        if let Some(path) = &self.tts_config.transcript_path {
            let logger = JsonlTrajectoryLogger::new(path)?;
            logger.log_record(&telemetry)?;
        }

        let selected_run = evaluated.swap_remove(selected_idx).run;
        Ok(TtsRunResult {
            selected_run,
            telemetry,
            applied_files,
        })
    }

    fn build_single_shot_result(
        &self,
        run: AgentRunResult,
        started: Instant,
    ) -> Result<TtsRunResult, AgentError> {
        let public_passed = matches!(
            run.status,
            RunStatus::Completed | RunStatus::ExitGateCompleted
        );
        let summary = TtsCandidateSummary {
            candidate_index: 0,
            status: run.status,
            debug_rounds: 0,
            public_passed,
            distinguishing_passed: 0,
            distinguishing_total: 0,
            critic_score: None,
            diff_bytes: 0,
            patch_fingerprint: String::new(),
            prompt_tokens: run.telemetry.total_prompt_tokens,
            completion_tokens: run.telemetry.total_completion_tokens,
            total_tokens: run.telemetry.total_tokens,
            wall_s: run.telemetry.total_wall_s,
        };
        let telemetry = TtsTelemetry {
            candidate_count: 1,
            escalated: false,
            candidates_executed: 1,
            debug_rounds_used: 0,
            max_candidates_cap: self.tts_config.max_candidates,
            max_debug_rounds_cap: self.tts_config.max_debug_rounds,
            per_task_timeout_secs: self.tts_config.per_task_timeout.as_secs(),
            prefix_reused: false,
            survivor_indices: if public_passed { vec![0] } else { Vec::new() },
            distinguishing_test_names: Vec::new(),
            distinguishing_pass_matrix: Vec::new(),
            critic_scores: vec![None],
            critic_fallback_used: true,
            selected_candidate_index: 0,
            total_prompt_tokens: run.telemetry.total_prompt_tokens,
            total_completion_tokens: run.telemetry.total_completion_tokens,
            total_tokens: run.telemetry.total_tokens,
            total_wall_s: started.elapsed().as_secs_f64(),
            timed_out: run.status == RunStatus::TimedOut,
            candidates: vec![summary],
        };
        if let Some(path) = &self.tts_config.transcript_path {
            let logger = JsonlTrajectoryLogger::new(path)?;
            logger.log_record(&telemetry)?;
        }
        Ok(TtsRunResult {
            selected_run: run,
            telemetry,
            applied_files: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tts_config_rejects_out_of_bounds_caps() {
        assert!(TtsConfig::default().validate().is_ok());

        let zero = TtsConfig {
            candidates: 0,
            ..Default::default()
        };
        assert!(matches!(zero.validate(), Err(AgentError::InvalidConfig(_))));

        let too_many = TtsConfig {
            candidates: 9,
            ..Default::default()
        };
        assert!(matches!(
            too_many.validate(),
            Err(AgentError::InvalidConfig(_))
        ));

        let too_many_rounds = TtsConfig {
            max_debug_rounds: 4,
            ..Default::default()
        };
        assert!(matches!(
            too_many_rounds.validate(),
            Err(AgentError::InvalidConfig(_))
        ));

        let zero_timeout = TtsConfig {
            per_task_timeout: Duration::ZERO,
            ..Default::default()
        };
        assert!(matches!(
            zero_timeout.validate(),
            Err(AgentError::InvalidConfig(_))
        ));
    }

    #[test]
    fn parse_synthesized_tests_handles_code_fences_and_malformed_json() {
        let fenced = "Here is the test:\n```json\n{\"distinguishing_tests\":[{\"name\":\"neg_input\",\"cmd\":[\"check\",\"-1\"]}]}\n```";
        let tests = parse_synthesized_tests(fenced, (0, 1));
        assert_eq!(tests.len(), 1);
        assert_eq!(tests[0].name, "neg_input");
        assert_eq!(tests[0].cmd, vec!["check", "-1"]);
        assert_eq!(tests[0].pair, (0, 1));

        assert!(parse_synthesized_tests("not json at all", (0, 1)).is_empty());
    }
}

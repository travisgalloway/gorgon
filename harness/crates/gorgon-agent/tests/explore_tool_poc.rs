//! End-to-end integration tests and deterministic A/B PoC benchmark for the opt-in
//! backend-agnostic `explore` code-graph read tool (`#597`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use gorgon_agent::{
    AgentConfig, AgentModelBackend, AgentRuntime, BoxFuture, ExploreBackend, ExploreConfig,
    ExploreMode, ExploreRequest, ExploreResponse, GenerationOptions, ModelTurnOutput, PlanManager,
    PlanningPolicy, RunStatus, ScriptedBackend, SpannerCgExploreAdapter, WorkspaceToolDispatcher,
    EXPLORE_FALLBACK_HINT,
};
use gorgon_client::{ChatMessage, ToolCall};
use gorgon_tools::{line_hash, WorkspaceRoot};
use serde_json::json;
use tempfile::TempDir;

/// Captures system prompts passed to the model while returning a single final response.
struct PromptCapturingBackend {
    captured_system_prompts: Arc<std::sync::Mutex<Vec<String>>>,
}

impl AgentModelBackend for PromptCapturingBackend {
    fn backend_name(&self) -> &'static str {
        "prompt-capturing-test"
    }

    fn generate_turn<'a>(
        &'a mut self,
        messages: &'a [ChatMessage],
        _delta_prompt: &'a str,
        _options: GenerationOptions,
    ) -> BoxFuture<'a, Result<ModelTurnOutput, gorgon_agent::AgentError>> {
        Box::pin(async move {
            if let Some(sys) = messages.first() {
                self.captured_system_prompts
                    .lock()
                    .unwrap()
                    .push(sys.content.clone());
            }
            Ok(ModelTurnOutput {
                raw_text: "done".to_string(),
                plain_text: "done".to_string(),
                tool_calls: Vec::new(),
                prompt_tokens: 32,
                completion_tokens: 4,
                finish_reason: Some("stop".to_string()),
            })
        })
    }

    fn supports_rewind(&self) -> bool {
        false
    }

    fn snapshot<'a>(&'a mut self) -> BoxFuture<'a, Result<u64, gorgon_agent::AgentError>> {
        Box::pin(async { Ok(0) })
    }

    fn rewind<'a>(
        &'a mut self,
        _snapshot_id: u64,
    ) -> BoxFuture<'a, Result<(), gorgon_agent::AgentError>> {
        Box::pin(async { Ok(()) })
    }
}

/// Deterministic mock `ExploreBackend` counting invocations and returning canned payloads.
struct MockExploreBackend {
    calls: Arc<AtomicUsize>,
    response: ExploreResponse,
}

impl MockExploreBackend {
    fn new(response: ExploreResponse) -> (Self, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        (
            Self {
                calls: Arc::clone(&calls),
                response,
            },
            calls,
        )
    }
}

impl ExploreBackend for MockExploreBackend {
    fn explore<'a>(
        &'a self,
        _workspace: &'a WorkspaceRoot,
        _request: &'a ExploreRequest,
    ) -> BoxFuture<'a, ExploreResponse> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.response.clone()
        })
    }
}

fn create_fake_explore_script(dir: &Path, name: &str, unix_body: &str, win_body: &str) -> PathBuf {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = win_body;
        let path = dir.join(format!("{name}.sh"));
        let script = format!("#!/bin/sh\n{unix_body}\n");
        fs::write(&path, script).unwrap();
        let mut perms = fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).unwrap();
        path
    }
    #[cfg(windows)]
    {
        let _ = unix_body;
        let path = dir.join(format!("{name}.cmd"));
        let script = format!("@echo off\r\n{win_body}\r\n");
        fs::write(&path, script).unwrap();
        path
    }
}

fn make_tool_call_turn(thought: &str, name: &str, arguments: serde_json::Value) -> String {
    let payload = json!({
        "name": name,
        "arguments": arguments,
    });
    format!("{thought}\n<tool_call>\n{payload}\n</tool_call>")
}

#[tokio::test]
async fn auto_detection_and_explicit_overrides_control_explore_registration() {
    // 1. Unindexed workspace under Auto mode -> omitted from <tools> and active schemas.
    let dir = TempDir::new().unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();
    let captured = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut backend = PromptCapturingBackend {
        captured_system_prompts: Arc::clone(&captured),
    };
    let runtime = AgentRuntime::new(AgentConfig {
        planning_policy: PlanningPolicy::None,
        ..Default::default()
    });
    let res = runtime
        .run("inspect", ws.clone(), &mut backend)
        .await
        .unwrap();
    assert_eq!(res.status, RunStatus::Completed);
    let prompt_unindexed = captured.lock().unwrap().pop().unwrap();
    assert!(
        !prompt_unindexed.contains("\"name\":\"explore\""),
        "unindexed workspace under Auto mode must omit explore"
    );

    // 2. Explicit Enabled override on unindexed workspace -> registered.
    let runtime_enabled = AgentRuntime::new(AgentConfig {
        planning_policy: PlanningPolicy::None,
        explore: ExploreConfig {
            mode: ExploreMode::Enabled,
            ..Default::default()
        },
        ..Default::default()
    });
    runtime_enabled
        .run("inspect", ws.clone(), &mut backend)
        .await
        .unwrap();
    let prompt_enabled = captured.lock().unwrap().pop().unwrap();
    assert!(prompt_enabled.contains("\"name\":\"explore\""));

    // 3. Indexed workspace (spannercg.json) under Auto mode -> registered.
    fs::write(dir.path().join("spannercg.json"), "{}").unwrap();
    runtime
        .run("inspect", ws.clone(), &mut backend)
        .await
        .unwrap();
    let prompt_indexed = captured.lock().unwrap().pop().unwrap();
    assert!(prompt_indexed.contains("\"name\":\"explore\""));

    // 4. Indexed workspace under Disabled override -> omitted.
    let runtime_disabled = AgentRuntime::new(AgentConfig {
        planning_policy: PlanningPolicy::None,
        explore: ExploreConfig {
            mode: ExploreMode::Disabled,
            ..Default::default()
        },
        ..Default::default()
    });
    runtime_disabled
        .run("inspect", ws.clone(), &mut backend)
        .await
        .unwrap();
    let prompt_disabled = captured.lock().unwrap().pop().unwrap();
    assert!(!prompt_disabled.contains("\"name\":\"explore\""));

    // 5. .spannercg/ directory marker under Auto mode -> registered.
    fs::remove_file(dir.path().join("spannercg.json")).unwrap();
    fs::create_dir(dir.path().join(".spannercg")).unwrap();
    let dispatcher = WorkspaceToolDispatcher::new(ws, PlanManager::new(PlanningPolicy::None));
    assert!(dispatcher
        .active_schemas()
        .iter()
        .any(|s| s.name == "explore"));
}

#[tokio::test]
async fn explore_rejects_invalid_arguments_without_invoking_backend() {
    let dir = TempDir::new().unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();
    let (mock_backend, calls) = MockExploreBackend::new(ExploreResponse::success(
        "should not run".to_string(),
        false,
    ));

    let mut dispatcher = WorkspaceToolDispatcher::new(ws, PlanManager::new(PlanningPolicy::None))
        .with_explore(
            ExploreConfig {
                mode: ExploreMode::Enabled,
                ..Default::default()
            },
            Some(Arc::new(mock_backend)),
        );

    let invalid_cases = [
        json!({}),
        json!({ "query": "" }),
        json!({ "query": "   " }),
        json!({ "query": "AgentRuntime", "max_files": 0 }),
        json!({ "query": "AgentRuntime", "max_files": 25 }),
        json!({ "query": "AgentRuntime", "repo": "forbidden-spanner-arg" }),
    ];

    for args in invalid_cases {
        let obs = dispatcher
            .dispatch_async(&ToolCall {
                name: "explore".to_string(),
                arguments: args.clone(),
            })
            .await;
        assert!(
            obs.is_error,
            "expected invalid explore args `{args}` to be rejected, got: {:?}",
            obs.output
        );
    }

    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "backend must never be invoked when argument/schema validation fails"
    );
}

#[tokio::test]
async fn subprocess_adapter_enforces_workspace_cwd_byte_cap_timeout_and_fallbacks() {
    let ws_dir = TempDir::new().unwrap();
    let bin_dir = TempDir::new().unwrap();
    let ws = WorkspaceRoot::new(ws_dir.path()).unwrap();

    // 1. Workspace current_dir containment
    let cwd_script = create_fake_explore_script(bin_dir.path(), "fake_cwd", "pwd", "cd");
    let adapter_cwd = SpannerCgExploreAdapter::new(Some(cwd_script));
    let resp_cwd = adapter_cwd
        .explore(
            &ws,
            &ExploreRequest {
                query: "cwd_check".to_string(),
                max_files: 4,
                timeout: Duration::from_secs(5),
                max_output_bytes: 4096,
            },
        )
        .await;
    assert!(resp_cwd.available && !resp_cwd.fallback);
    let reported_cwd = PathBuf::from(resp_cwd.content.unwrap().trim());
    let canonical_reported = fs::canonicalize(&reported_cwd).unwrap_or(reported_cwd);
    let canonical_ws = fs::canonicalize(ws.root()).unwrap_or_else(|_| ws.root().to_path_buf());
    assert_eq!(canonical_reported, canonical_ws);

    // 2. UTF-8 byte cap truncation
    let big_script = create_fake_explore_script(
        bin_dir.path(),
        "fake_big",
        "printf '0123456789abcdef0123456789abcdef0123456789abcdef'",
        "echo 0123456789abcdef0123456789abcdef0123456789abcdef",
    );
    let adapter_big = SpannerCgExploreAdapter::new(Some(big_script));
    let resp_big = adapter_big
        .explore(
            &ws,
            &ExploreRequest {
                query: "big".to_string(),
                max_files: 4,
                timeout: Duration::from_secs(5),
                max_output_bytes: 16,
            },
        )
        .await;
    assert!(resp_big.available && !resp_big.fallback);
    assert!(resp_big.truncated);
    assert!(resp_big.content.as_deref().unwrap().len() <= 16);

    // 3. Wall-clock timeout -> graceful fallback
    let slow_script = create_fake_explore_script(
        bin_dir.path(),
        "fake_slow",
        "exec sleep 5",
        "cd /d %TEMP%\r\nping -n 6 127.0.0.1 >nul",
    );
    let adapter_slow = SpannerCgExploreAdapter::new(Some(slow_script));
    let resp_slow = adapter_slow
        .explore(
            &ws,
            &ExploreRequest {
                query: "slow".to_string(),
                max_files: 4,
                timeout: Duration::from_millis(150),
                max_output_bytes: 4096,
            },
        )
        .await;
    assert!(!resp_slow.available);
    assert!(resp_slow.fallback);
    assert!(resp_slow
        .reason
        .as_deref()
        .unwrap_or("")
        .contains("timed out"));
    assert_eq!(resp_slow.hint.as_deref(), Some(EXPLORE_FALLBACK_HINT));

    // 4. Non-zero exit -> graceful fallback
    let fail_script = create_fake_explore_script(
        bin_dir.path(),
        "fake_fail",
        "echo 'spanner backend offline' >&2; exit 2",
        "echo spanner backend offline 1>&2\r\nexit /b 2",
    );
    let adapter_fail = SpannerCgExploreAdapter::new(Some(fail_script));
    let resp_fail = adapter_fail
        .explore(
            &ws,
            &ExploreRequest {
                query: "fail".to_string(),
                max_files: 4,
                timeout: Duration::from_secs(5),
                max_output_bytes: 4096,
            },
        )
        .await;
    assert!(!resp_fail.available);
    assert!(resp_fail.fallback);
    assert!(resp_fail
        .reason
        .as_deref()
        .unwrap_or("")
        .contains("exited with status"));
    assert_eq!(resp_fail.hint.as_deref(), Some(EXPLORE_FALLBACK_HINT));
}

#[tokio::test]
async fn subprocess_adapter_forwards_flag_like_query_after_double_dash() {
    let ws_dir = TempDir::new().unwrap();
    let bin_dir = TempDir::new().unwrap();
    let ws = WorkspaceRoot::new(ws_dir.path()).unwrap();

    let argv_script = create_fake_explore_script(
        bin_dir.path(),
        "fake_argv",
        "printf '%s\\n' \"$@\"",
        "echo %*",
    );
    let adapter = SpannerCgExploreAdapter::new(Some(argv_script));
    let resp = adapter
        .explore(
            &ws,
            &ExploreRequest {
                query: "--repo=outside".to_string(),
                max_files: 4,
                timeout: Duration::from_secs(5),
                max_output_bytes: 4096,
            },
        )
        .await;
    assert!(resp.available && !resp.fallback);
    let content = resp.content.unwrap();
    #[cfg(unix)]
    {
        let args: Vec<&str> = content.lines().collect();
        assert_eq!(
            args,
            vec!["explore", "--max-files", "4", "--", "--repo=outside"]
        );
    }
    #[cfg(windows)]
    {
        let trimmed = content.trim();
        let dd_idx = trimmed
            .find("-- ")
            .expect("expected `-- ` separator in forwarded arguments");
        let query_idx = trimmed
            .find("--repo=outside")
            .expect("expected flag-like query in forwarded arguments");
        assert!(
            query_idx > dd_idx,
            "flag-like query must appear after `--`: {trimmed}"
        );
    }
}

#[tokio::test]
async fn explore_header_only_mention_is_not_registered_and_post_stamp_truncation_and_dedup_apply() {
    let dir = TempDir::new().unwrap();
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::write(dir.path().join("spannercg.json"), "{}").unwrap();
    fs::write(
        dir.path().join("src/mentioned.rs"),
        "pub fn mentioned() {}\n",
    )
    .unwrap();
    fs::write(dir.path().join("src/real.rs"), "pub fn real() {}\n").unwrap();
    let ws = WorkspaceRoot::new(dir.path()).unwrap();

    // 1. Header-only mention (no fenced verbatim code block) -> NOT registered, stamped_hashlines=false.
    let (mock_header_only, _) = MockExploreBackend::new(ExploreResponse::success(
        "**`src/mentioned.rs`**\nSummary: helper module only.\n".to_string(),
        false,
    ));
    let mut dispatcher =
        WorkspaceToolDispatcher::new(ws.clone(), PlanManager::new(PlanningPolicy::None))
            .with_explore(ExploreConfig::default(), Some(Arc::new(mock_header_only)));

    let obs = dispatcher
        .dispatch_async(&ToolCall {
            name: "explore".to_string(),
            arguments: json!({ "query": "mentioned" }),
        })
        .await;
    assert!(!obs.is_error);
    assert_eq!(obs.output["available"], json!(true));
    assert_eq!(obs.output["stamped_hashlines"], json!(false));
    assert!(obs.output.get("referenced_files").is_none());
    assert!(
        !dispatcher.read_registry().is_read("src/mentioned.rs"),
        "header-only file mention must not be registered in FileReadRegistry"
    );

    // 2. Duplicate canonical paths are deduplicated and post-stamping truncation enforces max_output_bytes.
    let dup_payload = "\
**`src/real.rs`**
```rust
1\tpub fn real() {}
```

**`src/./real.rs`**
```rust
1\tpub fn real() {}
```
";
    let (mock_dup, _) =
        MockExploreBackend::new(ExploreResponse::success(dup_payload.to_string(), false));
    let mut dispatcher_dup =
        WorkspaceToolDispatcher::new(ws.clone(), PlanManager::new(PlanningPolicy::None))
            .with_explore(ExploreConfig::default(), Some(Arc::new(mock_dup)));
    let obs_dup = dispatcher_dup
        .dispatch_async(&ToolCall {
            name: "explore".to_string(),
            arguments: json!({ "query": "real" }),
        })
        .await;
    assert!(!obs_dup.is_error);
    assert_eq!(obs_dup.output["referenced_files"], json!(["src/real.rs"]));
    assert_eq!(obs_dup.output["stamped_hashlines"], json!(true));

    // 3. Post-stamping truncation caps output at max_output_bytes and sets truncated=true.
    let tight_cap = dup_payload.len(); // raw fits, but Hashline stamping expands past tight_cap
    let (mock_cap, _) =
        MockExploreBackend::new(ExploreResponse::success(dup_payload.to_string(), false));
    let mut dispatcher_cap =
        WorkspaceToolDispatcher::new(ws, PlanManager::new(PlanningPolicy::None)).with_explore(
            ExploreConfig {
                max_output_bytes: tight_cap,
                ..Default::default()
            },
            Some(Arc::new(mock_cap)),
        );
    let obs_cap = dispatcher_cap
        .dispatch_async(&ToolCall {
            name: "explore".to_string(),
            arguments: json!({ "query": "real" }),
        })
        .await;
    assert!(!obs_cap.is_error);
    assert_eq!(obs_cap.output["truncated"], json!(true));
    assert!(obs_cap.output["content"].as_str().unwrap().len() <= tight_cap);
}

#[tokio::test]
async fn explore_stamps_hashlines_and_unlocks_next_turn_edit_while_rejecting_external_paths() {
    let outer_dir = TempDir::new().unwrap();
    let outside_file = outer_dir.path().join("outside.rs");
    fs::write(&outside_file, "pub fn secret() {}\n").unwrap();

    let ws_path = outer_dir.path().join("repo");
    fs::create_dir_all(ws_path.join("src")).unwrap();
    fs::write(ws_path.join("spannercg.json"), "{}").unwrap();
    let pricing_src = "pub fn discount(price: i32) -> i32 {\n    price - 1\n}\n";
    fs::write(ws_path.join("src/pricing.rs"), pricing_src).unwrap();

    let ws = WorkspaceRoot::new(&ws_path).unwrap();

    // Backend returns verbatim numbered source for a valid workspace file PLUS an external path
    // and a non-existent path; only `src/pricing.rs` may be registered in FileReadRegistry.
    let raw_explore_output = "\
**`src/pricing.rs`**
```rust
1\tpub fn discount(price: i32) -> i32 {
2\t    price - 1
3\t}
```

**`../outside.rs`**
```rust
1\tpub fn secret() {}
```

**`src/ghost.rs`**
```rust
1\tpub fn ghost() {}
```
";
    let (mock_backend, _) = MockExploreBackend::new(ExploreResponse::success(
        raw_explore_output.to_string(),
        false,
    ));

    // Verify directly on dispatcher that external/non-existent paths are never registered.
    let mut dispatcher =
        WorkspaceToolDispatcher::new(ws.clone(), PlanManager::new(PlanningPolicy::None))
            .with_explore(ExploreConfig::default(), Some(Arc::new(mock_backend)));

    let obs = dispatcher
        .dispatch_async(&ToolCall {
            name: "explore".to_string(),
            arguments: json!({ "query": "discount" }),
        })
        .await;
    assert!(!obs.is_error);
    assert_eq!(obs.output["available"], json!(true));
    assert_eq!(obs.output["stamped_hashlines"], json!(true));
    assert_eq!(obs.output["referenced_files"], json!(["src/pricing.rs"]));
    assert!(dispatcher.read_registry().is_read("src/pricing.rs"));
    assert!(!dispatcher.read_registry().is_read("../outside.rs"));
    assert!(!dispatcher.read_registry().is_read("outside.rs"));
    assert!(!dispatcher.read_registry().is_read("src/ghost.rs"));

    // End-to-end 1-turn explore -> Turn-2 Hashline edit without any `read` call.
    let line2_hash = line_hash("    price - 1", false);
    let (mock_backend_rt, _) = MockExploreBackend::new(ExploreResponse::success(
        raw_explore_output.to_string(),
        false,
    ));
    let mut scripted = ScriptedBackend::new(vec![
        make_tool_call_turn(
            "Query the code graph for discount.",
            "explore",
            json!({ "query": "discount", "max_files": 4 }),
        ),
        make_tool_call_turn(
            "Apply anchored Hashline edit directly using the stamped anchor.",
            "edit",
            json!({
                "path": "src/pricing.rs",
                "edits": [{
                    "op": "replace_range",
                    "start": { "line_number": 2, "hash": line2_hash },
                    "end": { "line_number": 2, "hash": line2_hash },
                    "new_lines": ["    price - 5"]
                }]
            }),
        ),
        "Updated discount in src/pricing.rs to subtract 5.".to_string(),
    ]);

    let runtime = AgentRuntime::new(AgentConfig {
        planning_policy: PlanningPolicy::None,
        explore: ExploreConfig::default(),
        explore_backend: Some(Arc::new(mock_backend_rt)),
        ..Default::default()
    });
    let res = runtime
        .run("Change discount to subtract 5.", ws.clone(), &mut scripted)
        .await
        .unwrap();
    assert_eq!(res.status, RunStatus::Completed);
    assert_eq!(res.telemetry.total_turns, 3);
    assert!(res.turns[0].tool_observations[0].output["content"]
        .as_str()
        .unwrap()
        .contains(&format!("2:{line2_hash}|     price - 1")));
    assert!(!res.turns[1].tool_observations[0].is_error);
    let updated = fs::read_to_string(ws_path.join("src/pricing.rs")).unwrap();
    assert!(updated.contains("price - 5"));
}

/// Deterministic A/B PoC benchmark comparing `explore`-enabled vs `glob`/`grep`/`read`-only
/// baselines across a 3-task multi-file codebase suite plus a graceful-fallback resilience run.
#[tokio::test]
async fn deterministic_poc_benchmark_explore_vs_glob_grep_read_baseline() {
    struct BenchTaskSpec {
        name: &'static str,
        target_file: &'static str,
        target_line_no: usize,
        old_line: &'static str,
        new_line: &'static str,
        explore_payload: &'static str,
        grep_pattern: &'static str,
    }

    let tasks = [
        BenchTaskSpec {
            name: "cross_file_caller_fix",
            target_file: "src/billing.rs",
            target_line_no: 2,
            old_line: "    subtotal * 100",
            new_line: "    subtotal.saturating_mul(100)",
            explore_payload: "**`src/billing.rs`**\n```rust\n1\tpub fn to_cents(subtotal: i64) -> i64 {\n2\t    subtotal * 100\n3\t}\n```\n\n**`src/checkout.rs`**\n```rust\n1\tuse crate::billing::to_cents;\n2\tpub fn charge(total: i64) -> i64 { to_cents(total) }\n```\n",
            grep_pattern: "to_cents",
        },
        BenchTaskSpec {
            name: "config_propagation_fix",
            target_file: "src/config.rs",
            target_line_no: 2,
            old_line: "pub const DEFAULT_RETRY_LIMIT: usize = 1;",
            new_line: "pub const DEFAULT_RETRY_LIMIT: usize = 3;",
            explore_payload: "**`src/config.rs`**\n```rust\n1\t// Retry configuration\n2\tpub const DEFAULT_RETRY_LIMIT: usize = 1;\n```\n\n**`src/client.rs`**\n```rust\n1\tuse crate::config::DEFAULT_RETRY_LIMIT;\n2\tpub fn retries() -> usize { DEFAULT_RETRY_LIMIT }\n```\n",
            grep_pattern: "DEFAULT_RETRY_LIMIT",
        },
        BenchTaskSpec {
            name: "handler_validation_fix",
            target_file: "src/handler.rs",
            target_line_no: 2,
            old_line: "    if limit == 0 { return 100; }",
            new_line: "    if limit == 0 || limit > 50 { return 50; }",
            explore_payload: "**`src/handler.rs`**\n```rust\n1\tpub fn clamp_limit(limit: usize) -> usize {\n2\t    if limit == 0 { return 100; }\n3\t    limit\n4\t}\n```\n\n**`src/routes.rs`**\n```rust\n1\tuse crate::handler::clamp_limit;\n2\tpub fn list_items(n: usize) -> usize { clamp_limit(n) }\n```\n",
            grep_pattern: "clamp_limit",
        },
    ];

    let setup_repo = || -> TempDir {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("spannercg.json"), "{}").unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(
            dir.path().join("src/billing.rs"),
            "pub fn to_cents(subtotal: i64) -> i64 {\n    subtotal * 100\n}\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("src/checkout.rs"),
            "use crate::billing::to_cents;\npub fn charge(total: i64) -> i64 { to_cents(total) }\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("src/config.rs"),
            "// Retry configuration\npub const DEFAULT_RETRY_LIMIT: usize = 1;\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("src/client.rs"),
            "use crate::config::DEFAULT_RETRY_LIMIT;\npub fn retries() -> usize { DEFAULT_RETRY_LIMIT }\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("src/handler.rs"),
            "pub fn clamp_limit(limit: usize) -> usize {\n    if limit == 0 { return 100; }\n    limit\n}\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("src/routes.rs"),
            "use crate::handler::clamp_limit;\npub fn list_items(n: usize) -> usize { clamp_limit(n) }\n",
        )
        .unwrap();
        dir
    };

    let mut baseline_turns = 0usize;
    let mut baseline_prompt_tokens = 0usize;
    let mut baseline_first_pass_edits = 0usize;

    let mut explore_turns = 0usize;
    let mut explore_prompt_tokens = 0usize;
    let mut explore_first_pass_edits = 0usize;
    let mut explore_fallbacks = 0usize;
    let mut explore_calls = 0usize;

    for task in &tasks {
        let anchor_hash = line_hash(task.old_line, task.target_line_no == 1);

        // Baseline arm: glob -> grep -> read -> edit -> final (5 turns)
        {
            let dir = setup_repo();
            let ws = WorkspaceRoot::new(dir.path()).unwrap();
            let mut scripted = ScriptedBackend::new(vec![
                make_tool_call_turn(
                    "List source files.",
                    "glob",
                    json!({ "pattern": "src/*.rs" }),
                ),
                make_tool_call_turn(
                    "Search for symbol references.",
                    "grep",
                    json!({ "pattern": task.grep_pattern }),
                ),
                make_tool_call_turn(
                    "Read target file with Hashline anchors.",
                    "read",
                    json!({ "path": task.target_file }),
                ),
                make_tool_call_turn(
                    "Apply Hashline edit.",
                    "edit",
                    json!({
                        "path": task.target_file,
                        "edits": [{
                            "op": "replace_range",
                            "start": { "line_number": task.target_line_no, "hash": anchor_hash },
                            "end": { "line_number": task.target_line_no, "hash": anchor_hash },
                            "new_lines": [task.new_line]
                        }]
                    }),
                ),
                format!("Completed {}", task.name),
            ]);
            let runtime = AgentRuntime::new(AgentConfig {
                planning_policy: PlanningPolicy::None,
                explore: ExploreConfig {
                    mode: ExploreMode::Disabled,
                    ..Default::default()
                },
                ..Default::default()
            });
            let res = runtime.run(task.name, ws, &mut scripted).await.unwrap();
            assert_eq!(res.status, RunStatus::Completed);
            baseline_turns += res.telemetry.total_turns;
            baseline_prompt_tokens += res.telemetry.total_prompt_tokens;
            if !res.turns[3].tool_observations[0].is_error {
                baseline_first_pass_edits += 1;
            }
            assert!(fs::read_to_string(dir.path().join(task.target_file))
                .unwrap()
                .contains(task.new_line));
        }

        // Explore arm: explore -> edit -> final (3 turns)
        {
            let dir = setup_repo();
            let ws = WorkspaceRoot::new(dir.path()).unwrap();
            let (mock_backend, _) = MockExploreBackend::new(ExploreResponse::success(
                task.explore_payload.to_string(),
                false,
            ));
            let mut scripted = ScriptedBackend::new(vec![
                make_tool_call_turn(
                    "Query code graph for target and callers.",
                    "explore",
                    json!({ "query": task.grep_pattern, "max_files": 4 }),
                ),
                make_tool_call_turn(
                    "Apply Hashline edit directly.",
                    "edit",
                    json!({
                        "path": task.target_file,
                        "edits": [{
                            "op": "replace_range",
                            "start": { "line_number": task.target_line_no, "hash": anchor_hash },
                            "end": { "line_number": task.target_line_no, "hash": anchor_hash },
                            "new_lines": [task.new_line]
                        }]
                    }),
                ),
                format!("Completed {}", task.name),
            ]);
            let runtime = AgentRuntime::new(AgentConfig {
                planning_policy: PlanningPolicy::None,
                explore: ExploreConfig::default(),
                explore_backend: Some(Arc::new(mock_backend)),
                ..Default::default()
            });
            let res = runtime.run(task.name, ws, &mut scripted).await.unwrap();
            assert_eq!(res.status, RunStatus::Completed);
            explore_turns += res.telemetry.total_turns;
            explore_prompt_tokens += res.telemetry.total_prompt_tokens;
            explore_calls += 1;
            if res.turns[0].tool_observations[0].output["fallback"] == json!(true) {
                explore_fallbacks += 1;
            }
            if !res.turns[1].tool_observations[0].is_error {
                explore_first_pass_edits += 1;
            }
            assert!(fs::read_to_string(dir.path().join(task.target_file))
                .unwrap()
                .contains(task.new_line));
        }
    }

    // Fallback resilience arm: missing binary degrades cleanly and completes via grep + read + edit
    {
        let dir = setup_repo();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let anchor_hash = line_hash("    subtotal * 100", false);
        let mut scripted = ScriptedBackend::new(vec![
            make_tool_call_turn(
                "Attempt explore first.",
                "explore",
                json!({ "query": "to_cents" }),
            ),
            make_tool_call_turn(
                "Fall back to read after explore unavailability.",
                "read",
                json!({ "path": "src/billing.rs" }),
            ),
            make_tool_call_turn(
                "Apply Hashline edit.",
                "edit",
                json!({
                    "path": "src/billing.rs",
                    "edits": [{
                        "op": "replace_range",
                        "start": { "line_number": 2, "hash": anchor_hash },
                        "end": { "line_number": 2, "hash": anchor_hash },
                        "new_lines": ["    subtotal.saturating_mul(100)"]
                    }]
                }),
            ),
            "Completed via graceful fallback.".to_string(),
        ]);
        let runtime = AgentRuntime::new(AgentConfig {
            planning_policy: PlanningPolicy::None,
            explore: ExploreConfig {
                mode: ExploreMode::Auto,
                binary_path: Some(dir.path().join("nonexistent-spannercg-bin")),
                ..Default::default()
            },
            ..Default::default()
        });
        let res = runtime
            .run("fallback_resilience", ws, &mut scripted)
            .await
            .unwrap();
        assert_eq!(res.status, RunStatus::Completed);
        assert!(!res.turns[0].tool_observations[0].is_error);
        assert_eq!(
            res.turns[0].tool_observations[0].output["fallback"],
            json!(true)
        );
        assert_eq!(res.telemetry.rewind_count, 0);
    }

    assert_eq!(baseline_turns, 15);
    assert_eq!(explore_turns, 9);
    assert!(
        explore_turns < baseline_turns,
        "explore ({explore_turns} turns) must beat glob/grep/read baseline ({baseline_turns} turns)"
    );
    assert!(
        explore_prompt_tokens < baseline_prompt_tokens,
        "explore ({explore_prompt_tokens} prompt tokens) must beat baseline ({baseline_prompt_tokens} prompt tokens)"
    );
    assert_eq!(baseline_first_pass_edits, tasks.len());
    assert_eq!(explore_first_pass_edits, tasks.len());
    assert_eq!(explore_fallbacks, 0);
    assert_eq!(explore_calls, tasks.len());

    let turn_reduction_pct =
        ((baseline_turns - explore_turns) as f64 / baseline_turns as f64) * 100.0;
    let token_reduction_pct = ((baseline_prompt_tokens - explore_prompt_tokens) as f64
        / baseline_prompt_tokens as f64)
        * 100.0;
    eprintln!(
        "EXPLORE_POC_BENCHMARK: baseline_turns={baseline_turns} explore_turns={explore_turns} turn_reduction_pct={turn_reduction_pct:.1}% baseline_prompt_tokens={baseline_prompt_tokens} explore_prompt_tokens={explore_prompt_tokens} token_reduction_pct={token_reduction_pct:.1}% first_pass_edit_success={explore_first_pass_edits}/{} fallback_rate={explore_fallbacks}/{explore_calls}",
        tasks.len()
    );
}

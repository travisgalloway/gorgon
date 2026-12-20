//! Cross-platform sandbox execution drivers (Docker/Podman Engine API & optional WASI).

pub mod docker;
pub mod wasi;

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::process::Stdio;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt};

use crate::error::ToolError;
use crate::path::WorkspaceRoot;
use crate::sandbox::docker::DockerSandboxClient;

/// Default maximum captured bytes per output stream (stdout / stderr) for `CommandExecutor`.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 64 * 1024;

/// Default wall-clock timeout for a sandboxed command execution.
pub const DEFAULT_COMMAND_TIMEOUT: Duration = Duration::from_secs(30);

/// Boxed `Send` future alias used by dyn-compatible async traits in `gorgon-tools`.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Bind-mount access mode for container sandboxes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MountMode {
    /// Read-only mount (`:ro`).
    ReadOnly,
    /// Read-write mount (`:rw`).
    ReadWrite,
}

/// Host-to-container bind mount specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MountSpec {
    /// Canonical host path to mount.
    pub host_path: PathBuf,
    /// Absolute path inside the container.
    pub container_path: String,
    /// Read-only or read-write access mode.
    pub mode: MountMode,
}

impl MountSpec {
    /// Formats this mount as a Docker `HostConfig.Binds` entry (`host:container:ro|rw`).
    pub fn to_docker_bind(&self) -> String {
        let mode_str = match self.mode {
            MountMode::ReadOnly => "ro",
            MountMode::ReadWrite => "rw",
        };
        format!(
            "{}:{}:{}",
            self.host_path.display(),
            self.container_path,
            mode_str
        )
    }
}

/// Command execution request for a sandbox driver.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecSpec {
    /// Container image name (e.g. `"alpine:3.20"`).
    pub image: String,
    /// Command and arguments executed directly without an intermediate host shell.
    pub cmd: Vec<String>,
    /// Optional working directory inside the container.
    pub working_dir: Option<String>,
    /// Environment variables formatted as `KEY=VALUE`.
    #[serde(default)]
    pub env: Vec<String>,
    /// Bind mounts (workspace, read-only test harness, etc.).
    #[serde(default)]
    pub mounts: Vec<MountSpec>,
    /// Disable container networking (`NetworkMode = "none"`). Defaults to `true`.
    pub network_disabled: bool,
    /// Optional wall-clock timeout for container execution (start, wait, and log retrieval).
    /// When exceeded, `DockerSandboxClient::run` force-removes the container before returning
    /// [`crate::error::ToolError::SandboxTimeout`].
    #[serde(default)]
    pub timeout: Option<Duration>,
}

/// Result of executing a command inside a sandbox.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecResult {
    /// Process exit code (`0` indicates success).
    pub exit_code: i64,
    /// Captured standard output bytes.
    pub stdout: Vec<u8>,
    /// Captured standard error bytes.
    pub stderr: Vec<u8>,
}

/// Request parameters for [`CommandExecutor::exec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandRequest {
    /// Executable and arguments (`argv[0]` is invoked directly without a host shell).
    pub cmd: Vec<String>,
    /// Wall-clock timeout before terminating the child process or container.
    pub timeout: Duration,
    /// Maximum bytes retained for each of stdout and stderr before truncation.
    pub max_output_bytes: usize,
    /// Optional environment variable overrides `(KEY, VALUE)`.
    #[serde(default)]
    pub env: Vec<(String, String)>,
}

impl CommandRequest {
    /// Creates a command request with default timeout (30s) and output cap (64 KiB).
    pub fn new(cmd: Vec<String>) -> Self {
        Self {
            cmd,
            timeout: DEFAULT_COMMAND_TIMEOUT,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            env: Vec::new(),
        }
    }

    /// Sets the wall-clock timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Sets the per-stream output capture cap in bytes.
    pub fn with_max_output_bytes(mut self, max_bytes: usize) -> Self {
        self.max_output_bytes = max_bytes;
        self
    }
}

/// Structured result returned by [`CommandExecutor::exec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandOutput {
    /// Process exit code (`0` indicates success).
    pub exit_code: i64,
    /// Captured UTF-8 (lossy) stdout, capped at `max_output_bytes`.
    pub stdout: String,
    /// Captured UTF-8 (lossy) stderr, capped at `max_output_bytes`.
    pub stderr: String,
    /// `true` if stdout exceeded `max_output_bytes` and was truncated.
    pub stdout_truncated: bool,
    /// `true` if stderr exceeded `max_output_bytes` and was truncated.
    pub stderr_truncated: bool,
    /// Wall-clock execution time in milliseconds.
    pub elapsed_ms: u64,
}

/// Pluggable, cross-platform sandboxed command execution contract.
pub trait CommandExecutor: Send + Sync {
    /// Executes `req` rooted in `workspace` with strict timeout and output bounds.
    fn exec<'a>(
        &'a self,
        workspace: &'a WorkspaceRoot,
        req: &'a CommandRequest,
    ) -> BoxFuture<'a, Result<CommandOutput, ToolError>>;
}

fn truncate_bytes(bytes: &[u8], max_bytes: usize) -> (String, bool) {
    if bytes.len() > max_bytes {
        (
            String::from_utf8_lossy(&bytes[..max_bytes]).into_owned(),
            true,
        )
    } else {
        (String::from_utf8_lossy(bytes).into_owned(), false)
    }
}

/// [`CommandExecutor`] backed by [`DockerSandboxClient`] (Docker/Podman Engine API).
#[derive(Debug, Clone)]
pub struct DockerCommandExecutor {
    client: DockerSandboxClient,
    image: String,
    container_workspace: String,
    network_disabled: bool,
}

impl DockerCommandExecutor {
    /// Creates a container-backed executor using `client` and `image`.
    pub fn new(client: DockerSandboxClient, image: impl Into<String>) -> Self {
        Self {
            client,
            image: image.into(),
            container_workspace: "/workspace".to_string(),
            network_disabled: true,
        }
    }

    /// Overrides the container workspace mount path (default `/workspace`).
    pub fn with_container_workspace(mut self, path: impl Into<String>) -> Self {
        self.container_workspace = path.into();
        self
    }

    /// Configures whether container networking is disabled (default `true`).
    pub fn with_network_disabled(mut self, disabled: bool) -> Self {
        self.network_disabled = disabled;
        self
    }
}

impl CommandExecutor for DockerCommandExecutor {
    fn exec<'a>(
        &'a self,
        workspace: &'a WorkspaceRoot,
        req: &'a CommandRequest,
    ) -> BoxFuture<'a, Result<CommandOutput, ToolError>> {
        Box::pin(async move {
            if req.cmd.is_empty() {
                return Err(ToolError::InvalidArgument(
                    "command argv must not be empty".to_string(),
                ));
            }
            let started = Instant::now();
            let spec = ExecSpec {
                image: self.image.clone(),
                cmd: req.cmd.clone(),
                working_dir: Some(self.container_workspace.clone()),
                env: req.env.iter().map(|(k, v)| format!("{k}={v}")).collect(),
                mounts: vec![MountSpec {
                    host_path: workspace.root().to_path_buf(),
                    container_path: self.container_workspace.clone(),
                    mode: MountMode::ReadWrite,
                }],
                network_disabled: self.network_disabled,
                timeout: Some(req.timeout),
            };
            let res = self.client.run(&spec).await?;
            let (stdout, stdout_truncated) = truncate_bytes(&res.stdout, req.max_output_bytes);
            let (stderr, stderr_truncated) = truncate_bytes(&res.stderr, req.max_output_bytes);
            Ok(CommandOutput {
                exit_code: res.exit_code,
                stdout,
                stderr,
                stdout_truncated,
                stderr_truncated,
                elapsed_ms: started.elapsed().as_millis() as u64,
            })
        })
    }
}

/// Bounded workspace-contained local subprocess executor (`tokio::process::Command`).
///
/// Invokes `argv[0]` directly with `current_dir(workspace.root())`, `kill_on_drop(true)`,
/// bounded stdout/stderr capture, and explicit child termination on timeout across Linux,
/// macOS, and Windows.
#[derive(Debug, Clone, Default)]
pub struct LocalProcessCommandExecutor;

impl LocalProcessCommandExecutor {
    /// Creates a new local process executor.
    pub fn new() -> Self {
        Self
    }
}

async fn read_bounded<R: AsyncRead + Unpin>(
    mut reader: R,
    max_bytes: usize,
) -> std::io::Result<(Vec<u8>, bool)> {
    let mut captured = Vec::new();
    let mut truncated = false;
    let mut buf = [0u8; 4096];
    loop {
        let n = reader.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        if captured.len() < max_bytes {
            let remaining = max_bytes - captured.len();
            let take = remaining.min(n);
            captured.extend_from_slice(&buf[..take]);
            if take < n {
                truncated = true;
            }
        } else {
            truncated = true;
        }
    }
    Ok((captured, truncated))
}

impl CommandExecutor for LocalProcessCommandExecutor {
    fn exec<'a>(
        &'a self,
        workspace: &'a WorkspaceRoot,
        req: &'a CommandRequest,
    ) -> BoxFuture<'a, Result<CommandOutput, ToolError>> {
        Box::pin(async move {
            if req.cmd.is_empty() {
                return Err(ToolError::InvalidArgument(
                    "command argv must not be empty".to_string(),
                ));
            }
            if req.timeout.is_zero() {
                return Err(ToolError::SandboxTimeout(
                    "command timeout must be greater than zero".to_string(),
                ));
            }

            let started = Instant::now();
            let mut command = tokio::process::Command::new(&req.cmd[0]);
            command
                .args(&req.cmd[1..])
                .current_dir(workspace.root())
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            for (k, v) in &req.env {
                command.env(k, v);
            }

            let mut child = command.spawn().map_err(|err| {
                ToolError::SandboxError(format!("failed to spawn `{}`: {err}", req.cmd[0]))
            })?;

            let stdout_pipe = child.stdout.take();
            let stderr_pipe = child.stderr.take();
            let max_bytes = req.max_output_bytes;

            let mut stdout_task = tokio::spawn(async move {
                match stdout_pipe {
                    Some(pipe) => read_bounded(pipe, max_bytes).await,
                    None => Ok((Vec::new(), false)),
                }
            });
            let mut stderr_task = tokio::spawn(async move {
                match stderr_pipe {
                    Some(pipe) => read_bounded(pipe, max_bytes).await,
                    None => Ok((Vec::new(), false)),
                }
            });

            let wait_result = tokio::time::timeout(req.timeout, child.wait()).await;
            let status = match wait_result {
                Ok(Ok(status)) => status,
                Ok(Err(err)) => {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    stdout_task.abort();
                    stderr_task.abort();
                    return Err(ToolError::Io(err));
                }
                Err(_) => {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    stdout_task.abort();
                    stderr_task.abort();
                    return Err(ToolError::SandboxTimeout(format!(
                        "command `{}` exceeded timeout of {:?}",
                        req.cmd[0], req.timeout
                    )));
                }
            };

            let remaining = req.timeout.saturating_sub(started.elapsed());
            let drain_result = tokio::time::timeout(remaining, async {
                tokio::join!(&mut stdout_task, &mut stderr_task)
            })
            .await;

            let (stdout_res, stderr_res) = match drain_result {
                Ok(pair) => pair,
                Err(_) => {
                    stdout_task.abort();
                    stderr_task.abort();
                    return Err(ToolError::SandboxTimeout(format!(
                        "command `{}` output drain exceeded timeout of {:?}",
                        req.cmd[0], req.timeout
                    )));
                }
            };

            let (stdout_bytes, stdout_truncated) = stdout_res
                .map_err(|err| ToolError::SandboxError(format!("stdout reader failed: {err}")))?
                .map_err(ToolError::Io)?;
            let (stderr_bytes, stderr_truncated) = stderr_res
                .map_err(|err| ToolError::SandboxError(format!("stderr reader failed: {err}")))?
                .map_err(ToolError::Io)?;

            Ok(CommandOutput {
                exit_code: i64::from(status.code().unwrap_or(-1)),
                stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
                stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
                stdout_truncated,
                stderr_truncated,
                elapsed_ms: started.elapsed().as_millis() as u64,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn platform_echo_cmd(msg: &str) -> Vec<String> {
        #[cfg(windows)]
        {
            vec!["cmd".to_string(), "/C".to_string(), format!("echo {msg}")]
        }
        #[cfg(not(windows))]
        {
            vec![
                "sh".to_string(),
                "-c".to_string(),
                format!("printf '%s\\n' '{msg}'"),
            ]
        }
    }

    fn platform_large_output_cmd() -> Vec<String> {
        #[cfg(windows)]
        {
            vec![
                "cmd".to_string(),
                "/C".to_string(),
                "for /L %i in (1,1,64) do @echo 0123456789abcdef".to_string(),
            ]
        }
        #[cfg(not(windows))]
        {
            vec![
                "sh".to_string(),
                "-c".to_string(),
                "i=0; while [ $i -lt 64 ]; do printf '0123456789abcdef\\n'; i=$((i+1)); done"
                    .to_string(),
            ]
        }
    }

    fn platform_sleep_cmd() -> Vec<String> {
        #[cfg(windows)]
        {
            vec![
                "powershell".to_string(),
                "-NoProfile".to_string(),
                "-Command".to_string(),
                "Start-Sleep -Seconds 5".to_string(),
            ]
        }
        #[cfg(not(windows))]
        {
            vec!["sleep".to_string(), "5".to_string()]
        }
    }

    #[tokio::test]
    async fn local_executor_runs_command_and_captures_output() {
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let exec = LocalProcessCommandExecutor::new();

        let out = exec
            .exec(
                &ws,
                &CommandRequest::new(platform_echo_cmd("hello-sandbox")),
            )
            .await
            .unwrap();
        assert_eq!(out.exit_code, 0);
        assert!(out.stdout.contains("hello-sandbox"));
        assert!(!out.stdout_truncated);
        assert!(!out.stderr_truncated);
    }

    #[tokio::test]
    async fn local_executor_truncates_oversized_output() {
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let exec = LocalProcessCommandExecutor::new();

        let req = CommandRequest::new(platform_large_output_cmd()).with_max_output_bytes(64);
        let out = exec.exec(&ws, &req).await.unwrap();
        assert_eq!(out.exit_code, 0);
        assert!(out.stdout_truncated);
        assert!(out.stdout.len() <= 64);
    }

    #[tokio::test]
    async fn local_executor_enforces_timeout_and_cleans_up_child() {
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let exec = LocalProcessCommandExecutor::new();

        let req =
            CommandRequest::new(platform_sleep_cmd()).with_timeout(Duration::from_millis(120));
        let started = Instant::now();
        let err = exec.exec(&ws, &req).await.unwrap_err();
        assert!(matches!(err, ToolError::SandboxTimeout(_)));
        assert!(
            started.elapsed() < Duration::from_secs(4),
            "timeout took too long: {:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn local_executor_rejects_empty_argv() {
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let exec = LocalProcessCommandExecutor::new();

        let err = exec
            .exec(&ws, &CommandRequest::new(Vec::new()))
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgument(_)));
    }

    #[tokio::test]
    async fn truncation_never_panics_mid_utf8_character() {
        // 4-byte emoji + 3-byte CJK characters sliced at every byte boundary 0..=len.
        let sample = "🦀🚀日本語テスト";
        let raw = sample.as_bytes();
        for cap in 0..=raw.len() {
            let (truncated_str, was_truncated) = truncate_bytes(raw, cap);
            assert_eq!(was_truncated, cap < raw.len());
            assert!(std::str::from_utf8(truncated_str.as_bytes()).is_ok());

            let (bounded_bytes, bounded_trunc) = read_bounded(raw, cap).await.unwrap();
            assert_eq!(bounded_trunc, cap < raw.len());
            assert!(bounded_bytes.len() <= cap);
            let lossy = String::from_utf8_lossy(&bounded_bytes);
            assert!(std::str::from_utf8(lossy.as_bytes()).is_ok());
        }
    }
}

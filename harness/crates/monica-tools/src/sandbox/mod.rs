//! Cross-platform sandbox execution drivers (Docker/Podman Engine API & optional WASI).

pub mod docker;
pub mod wasi;

use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};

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

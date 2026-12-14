//! Direct Docker/Podman Engine HTTP/1.1 API driver over Unix domain sockets (Linux/macOS),
//! Windows named pipes (`\\.\pipe\docker_engine`), or `tcp://` / `http://` (`DOCKER_HOST`).
//!
//! Never shells out to `docker` or `podman` CLI binaries.

use std::path::PathBuf;

use bytes::Bytes;
use http::{Method, Request, StatusCode};
use http_body_util::{BodyExt, Full, Limited};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use tokio::net::TcpStream;

use crate::error::ToolError;
use crate::sandbox::{ExecResult, ExecSpec};

/// Default Unix domain socket path for Docker/Podman on Linux and macOS.
pub const DEFAULT_UNIX_SOCKET: &str = "/var/run/docker.sock";

/// Default Windows named pipe path for Docker Desktop / Podman on Windows.
pub const DEFAULT_WINDOWS_PIPE: &str = r"\\.\pipe\docker_engine";

/// Default maximum HTTP response body size accepted from the Docker/Podman Engine API (16 MiB).
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

/// Resolved container engine transport endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DockerEndpoint {
    /// POSIX Unix domain socket (`unix:///var/run/docker.sock`).
    UnixSocket(PathBuf),
    /// Windows named pipe (`\\.\pipe\docker_engine`).
    NamedPipe(String),
    /// TCP host:port (`tcp://127.0.0.1:2375` or `http://127.0.0.1:2375`).
    Tcp(String),
}

impl DockerEndpoint {
    /// Resolves the endpoint from `DOCKER_HOST` if set, otherwise selects the
    /// platform-native local transport (Unix socket on Unix, named pipe on Windows).
    pub fn from_env_or_default() -> Result<Self, ToolError> {
        match std::env::var("DOCKER_HOST") {
            Ok(val) if !val.trim().is_empty() => Self::parse(&val),
            _ => Ok(Self::platform_default()),
        }
    }

    /// Returns the platform-native default Docker/Podman endpoint.
    pub fn platform_default() -> Self {
        #[cfg(windows)]
        {
            Self::NamedPipe(DEFAULT_WINDOWS_PIPE.to_string())
        }
        #[cfg(not(windows))]
        {
            Self::UnixSocket(PathBuf::from(DEFAULT_UNIX_SOCKET))
        }
    }

    /// Parses a `DOCKER_HOST`-style URI (`unix://...`, `npipe://...`, `tcp://...`, `http://...`).
    pub fn parse(uri: &str) -> Result<Self, ToolError> {
        let trimmed = uri.trim();
        if let Some(path) = trimmed.strip_prefix("unix://") {
            if path.is_empty() {
                return Err(ToolError::InvalidArgument(
                    "unix:// DOCKER_HOST must include a socket path".to_string(),
                ));
            }
            return Ok(Self::UnixSocket(PathBuf::from(path)));
        }
        if let Some(pipe) = trimmed.strip_prefix("npipe://") {
            let normalized = pipe.replace('/', r"\");
            let pipe_path = if normalized.starts_with(r"\\") {
                normalized
            } else {
                format!(r"\\{}", normalized.trim_start_matches('\\'))
            };
            if pipe_path.trim_start_matches('\\').is_empty() {
                return Err(ToolError::InvalidArgument(
                    "npipe:// DOCKER_HOST must include a named pipe path".to_string(),
                ));
            }
            return Ok(Self::NamedPipe(pipe_path));
        }
        if let Some(addr) = trimmed
            .strip_prefix("tcp://")
            .or_else(|| trimmed.strip_prefix("http://"))
        {
            let host_port = addr.trim_end_matches('/');
            if host_port.is_empty() {
                return Err(ToolError::InvalidArgument(
                    "tcp:///http:// DOCKER_HOST must include host:port".to_string(),
                ));
            }
            return Ok(Self::Tcp(host_port.to_string()));
        }
        Err(ToolError::InvalidArgument(format!(
            "unsupported DOCKER_HOST scheme `{trimmed}` (expected unix://, npipe://, tcp://, or http://)"
        )))
    }

    /// Human-readable representation of this endpoint for diagnostics.
    pub fn display_uri(&self) -> String {
        match self {
            Self::UnixSocket(p) => format!("unix://{}", p.display()),
            Self::NamedPipe(p) => format!("npipe://{p}"),
            Self::Tcp(addr) => format!("tcp://{addr}"),
        }
    }
}

/// Demultiplexed stdout and stderr bytes from Docker's 8-byte framed log stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DemuxedLogs {
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

/// Demultiplexes Docker Engine's multiplexed log stream format.
///
/// Each frame starts with an 8-byte header:
/// - byte 0: stream type (`1` = stdout, `2` = stderr, `0` = stdin)
/// - bytes 1..4: reserved (`0`)
/// - bytes 4..8: big-endian `u32` payload length
pub fn demux_docker_stream(raw: &[u8]) -> Result<DemuxedLogs, ToolError> {
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut offset = 0;

    while offset < raw.len() {
        if raw.len() - offset < 8 {
            return Err(ToolError::SandboxError(format!(
                "truncated Docker stream frame header at byte offset {offset}"
            )));
        }
        let stream_type = raw[offset];
        let payload_len = u32::from_be_bytes([
            raw[offset + 4],
            raw[offset + 5],
            raw[offset + 6],
            raw[offset + 7],
        ]) as usize;
        offset += 8;

        if raw.len() - offset < payload_len {
            return Err(ToolError::SandboxError(format!(
                "truncated Docker stream frame payload: expected {payload_len} bytes, got {}",
                raw.len() - offset
            )));
        }
        let payload = &raw[offset..offset + payload_len];
        offset += payload_len;

        match stream_type {
            1 => stdout.extend_from_slice(payload),
            2 => stderr.extend_from_slice(payload),
            _ => {}
        }
    }

    Ok(DemuxedLogs { stdout, stderr })
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "PascalCase")]
struct DockerCreatePayload<'a> {
    image: &'a str,
    cmd: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    working_dir: Option<&'a str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    env: Vec<&'a str>,
    network_disabled: bool,
    attach_stdout: bool,
    attach_stderr: bool,
    tty: bool,
    host_config: DockerHostConfig,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "PascalCase")]
struct DockerHostConfig {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    binds: Vec<String>,
    network_mode: String,
}

#[derive(Debug, Deserialize)]
struct DockerCreateResponse {
    #[serde(rename = "Id")]
    id: String,
}

#[derive(Debug, Deserialize)]
struct DockerWaitResponse {
    #[serde(rename = "StatusCode")]
    status_code: i64,
}

#[derive(Debug, Deserialize)]
struct DockerErrorMessage {
    message: Option<String>,
}

/// Direct HTTP/1.1 client for the Docker/Podman Engine API.
#[derive(Debug, Clone)]
pub struct DockerSandboxClient {
    endpoint: DockerEndpoint,
    max_response_bytes: usize,
}

impl DockerSandboxClient {
    /// Creates a client using `DOCKER_HOST` or the platform-native default transport.
    pub fn from_env() -> Result<Self, ToolError> {
        Ok(Self::new(DockerEndpoint::from_env_or_default()?))
    }

    /// Creates a client targeting an explicit [`DockerEndpoint`].
    pub fn new(endpoint: DockerEndpoint) -> Self {
        Self {
            endpoint,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
        }
    }

    /// Overrides the maximum HTTP response body size (in bytes) accepted from the Engine API.
    pub fn with_max_response_bytes(mut self, max_bytes: usize) -> Self {
        self.max_response_bytes = max_bytes;
        self
    }

    /// Returns the configured transport endpoint.
    pub fn endpoint(&self) -> &DockerEndpoint {
        &self.endpoint
    }

    /// Pings the container engine (`GET /_ping`).
    pub async fn ping(&self) -> Result<(), ToolError> {
        let (status, body) = self.request(Method::GET, "/_ping", None).await?;
        if !status.is_success() {
            return Err(Self::map_error(status, &body));
        }
        Ok(())
    }

    /// Creates a container from `spec` (`POST /containers/create`) and returns its container ID.
    pub async fn create_container(&self, spec: &ExecSpec) -> Result<String, ToolError> {
        let payload = DockerCreatePayload {
            image: &spec.image,
            cmd: &spec.cmd,
            working_dir: spec.working_dir.as_deref(),
            env: spec.env.iter().map(String::as_str).collect(),
            network_disabled: spec.network_disabled,
            attach_stdout: true,
            attach_stderr: true,
            tty: false,
            host_config: DockerHostConfig {
                binds: spec.mounts.iter().map(|m| m.to_docker_bind()).collect(),
                network_mode: if spec.network_disabled {
                    "none".to_string()
                } else {
                    "bridge".to_string()
                },
            },
        };
        let json_body = serde_json::to_vec(&payload).map_err(|err| {
            ToolError::SandboxError(format!("failed to serialize create payload: {err}"))
        })?;
        let (status, body) = self
            .request(
                Method::POST,
                "/containers/create",
                Some(Bytes::from(json_body)),
            )
            .await?;
        if !status.is_success() {
            return Err(Self::map_error(status, &body));
        }
        let parsed: DockerCreateResponse = serde_json::from_slice(&body)
            .map_err(|err| ToolError::SandboxError(format!("invalid create response: {err}")))?;
        Ok(parsed.id)
    }

    /// Starts a created container (`POST /containers/{id}/start`).
    pub async fn start_container(&self, id: &str) -> Result<(), ToolError> {
        let encoded = encode_container_id(id)?;
        let path = format!("/containers/{encoded}/start");
        let (status, body) = self.request(Method::POST, &path, None).await?;
        if !status.is_success() && status != StatusCode::NOT_MODIFIED {
            return Err(Self::map_error(status, &body));
        }
        Ok(())
    }

    /// Waits for a container to exit (`POST /containers/{id}/wait`) and returns its exit code.
    pub async fn wait_container(&self, id: &str) -> Result<i64, ToolError> {
        let encoded = encode_container_id(id)?;
        let path = format!("/containers/{encoded}/wait");
        let (status, body) = self.request(Method::POST, &path, None).await?;
        if !status.is_success() {
            return Err(Self::map_error(status, &body));
        }
        let parsed: DockerWaitResponse = serde_json::from_slice(&body)
            .map_err(|err| ToolError::SandboxError(format!("invalid wait response: {err}")))?;
        Ok(parsed.status_code)
    }

    /// Fetches and demultiplexes container logs (`GET /containers/{id}/logs?stdout=true&stderr=true`).
    pub async fn container_logs(&self, id: &str) -> Result<DemuxedLogs, ToolError> {
        let encoded = encode_container_id(id)?;
        let path = format!("/containers/{encoded}/logs?stdout=true&stderr=true");
        let (status, body) = self.request(Method::GET, &path, None).await?;
        if !status.is_success() {
            return Err(Self::map_error(status, &body));
        }
        demux_docker_stream(&body)
    }

    /// Removes a container (`DELETE /containers/{id}?force=...`).
    pub async fn remove_container(&self, id: &str, force: bool) -> Result<(), ToolError> {
        let encoded = encode_container_id(id)?;
        let path = format!("/containers/{encoded}?force={force}");
        let (status, body) = self.request(Method::DELETE, &path, None).await?;
        if !status.is_success() && status != StatusCode::NOT_FOUND {
            return Err(Self::map_error(status, &body));
        }
        Ok(())
    }

    /// Runs a one-shot command in an ephemeral container (create -> start -> wait -> logs -> remove).
    ///
    /// If `spec.timeout` is set and execution exceeds that duration, the container is still
    /// force-removed via [`Self::remove_container`] before returning [`ToolError::SandboxTimeout`].
    pub async fn run(&self, spec: &ExecSpec) -> Result<ExecResult, ToolError> {
        let id = self.create_container(spec).await?;
        let exec_fut = async {
            self.start_container(&id).await?;
            let exit_code = self.wait_container(&id).await?;
            let logs = self.container_logs(&id).await?;
            Ok(ExecResult {
                exit_code,
                stdout: logs.stdout,
                stderr: logs.stderr,
            })
        };

        let outcome = match spec.timeout {
            Some(limit) => match tokio::time::timeout(limit, exec_fut).await {
                Ok(res) => res,
                Err(_) => Err(ToolError::SandboxTimeout(format!(
                    "container `{id}` exceeded execution timeout of {limit:?}"
                ))),
            },
            None => exec_fut.await,
        };

        // Always attempt cleanup so containers are not leaked on failure or timeout.
        let _ = self.remove_container(&id, true).await;
        outcome
    }

    fn map_error(status: StatusCode, body: &[u8]) -> ToolError {
        let msg = serde_json::from_slice::<DockerErrorMessage>(body)
            .ok()
            .and_then(|e| e.message)
            .filter(|m| !m.is_empty())
            .unwrap_or_else(|| String::from_utf8_lossy(body).trim().to_string());
        ToolError::SandboxError(format!("Engine API HTTP {}: {msg}", status.as_u16()))
    }

    async fn request(
        &self,
        method: Method,
        path: &str,
        body: Option<Bytes>,
    ) -> Result<(StatusCode, Bytes), ToolError> {
        let mut builder = Request::builder()
            .method(method)
            .uri(path)
            .header("Host", "localhost");
        let full_body = match body {
            Some(bytes) => {
                builder = builder.header("Content-Type", "application/json");
                Full::new(bytes)
            }
            None => Full::new(Bytes::new()),
        };
        let req = builder.body(full_body).map_err(|err| {
            ToolError::SandboxError(format!("failed to build HTTP request: {err}"))
        })?;

        match &self.endpoint {
            DockerEndpoint::Tcp(addr) => {
                let stream = TcpStream::connect(addr).await.map_err(|err| {
                    ToolError::SandboxUnavailable {
                        endpoint: self.endpoint.display_uri(),
                        reason: err.to_string(),
                    }
                })?;
                self.send_over_io(TokioIo::new(stream), req).await
            }
            DockerEndpoint::UnixSocket(socket_path) => {
                #[cfg(unix)]
                {
                    let stream =
                        tokio::net::UnixStream::connect(socket_path)
                            .await
                            .map_err(|err| ToolError::SandboxUnavailable {
                                endpoint: self.endpoint.display_uri(),
                                reason: err.to_string(),
                            })?;
                    self.send_over_io(TokioIo::new(stream), req).await
                }
                #[cfg(not(unix))]
                {
                    let _ = socket_path;
                    Err(ToolError::SandboxUnavailable {
                        endpoint: self.endpoint.display_uri(),
                        reason: "Unix domain sockets are not supported on this platform"
                            .to_string(),
                    })
                }
            }
            DockerEndpoint::NamedPipe(pipe_name) => {
                #[cfg(windows)]
                {
                    const ERROR_PIPE_BUSY: i32 = 231;
                    const MAX_ATTEMPTS: usize = 20;
                    const RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(25);

                    let mut attempt = 0;
                    let client = loop {
                        match tokio::net::windows::named_pipe::ClientOptions::new().open(pipe_name)
                        {
                            Ok(client) => break client,
                            Err(err)
                                if err.raw_os_error() == Some(ERROR_PIPE_BUSY)
                                    && attempt + 1 < MAX_ATTEMPTS =>
                            {
                                attempt += 1;
                                tokio::time::sleep(RETRY_DELAY).await;
                            }
                            Err(err) => {
                                return Err(ToolError::SandboxUnavailable {
                                    endpoint: self.endpoint.display_uri(),
                                    reason: err.to_string(),
                                });
                            }
                        }
                    };
                    self.send_over_io(TokioIo::new(client), req).await
                }
                #[cfg(not(windows))]
                {
                    let _ = pipe_name;
                    Err(ToolError::SandboxUnavailable {
                        endpoint: self.endpoint.display_uri(),
                        reason: "Windows named pipes are only supported on Windows".to_string(),
                    })
                }
            }
        }
    }

    async fn send_over_io<IO>(
        &self,
        io: IO,
        req: Request<Full<Bytes>>,
    ) -> Result<(StatusCode, Bytes), ToolError>
    where
        IO: hyper::rt::Read + hyper::rt::Write + Unpin + Send + 'static,
    {
        let (mut sender, conn) =
            http1::handshake(io)
                .await
                .map_err(|err| ToolError::SandboxUnavailable {
                    endpoint: self.endpoint.display_uri(),
                    reason: format!("HTTP/1.1 handshake failed: {err}"),
                })?;
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let resp = sender
            .send_request(req)
            .await
            .map_err(|err| ToolError::SandboxError(format!("HTTP request failed: {err}")))?;
        let status = resp.status();
        let max_bytes = self.max_response_bytes;
        let collected = Limited::new(resp.into_body(), max_bytes)
            .collect()
            .await
            .map_err(|err| {
                if err.is::<http_body_util::LengthLimitError>() {
                    ToolError::SandboxError(format!(
                        "Engine API HTTP response body exceeded maximum size of {max_bytes} bytes"
                    ))
                } else {
                    ToolError::SandboxError(format!("failed reading HTTP body: {err}"))
                }
            })?
            .to_bytes();
        Ok((status, collected))
    }
}

/// Percent-encodes a container ID/name for safe interpolation into an HTTP path segment
/// per RFC 3986 unreserved characters (`ALPHA / DIGIT / "-" / "." / "_" / "~"`).
fn encode_container_id(id: &str) -> Result<String, ToolError> {
    if id.trim().is_empty() {
        return Err(ToolError::InvalidArgument(
            "container id must not be empty".to_string(),
        ));
    }
    let mut encoded = String::with_capacity(id.len());
    for byte in id.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            encoded.push(byte as char);
        } else {
            use std::fmt::Write;
            let _ = write!(&mut encoded, "%{byte:02X}");
        }
    }
    Ok(encoded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox::{MountMode, MountSpec};
    use hyper::service::service_fn;
    use hyper::{body::Incoming, Response};
    use std::convert::Infallible;
    use std::sync::{Arc, Mutex};

    fn make_frame(stream_type: u8, payload: &[u8]) -> Vec<u8> {
        let mut frame = Vec::with_capacity(8 + payload.len());
        frame.push(stream_type);
        frame.extend_from_slice(&[0, 0, 0]);
        frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        frame.extend_from_slice(payload);
        frame
    }

    #[test]
    fn endpoint_parser_supports_unix_npipe_and_tcp() {
        assert_eq!(
            DockerEndpoint::parse("unix:///run/podman/podman.sock").unwrap(),
            DockerEndpoint::UnixSocket(PathBuf::from("/run/podman/podman.sock"))
        );
        assert_eq!(
            DockerEndpoint::parse("npipe:////./pipe/docker_engine").unwrap(),
            DockerEndpoint::NamedPipe(r"\\.\pipe\docker_engine".to_string())
        );
        assert_eq!(
            DockerEndpoint::parse("npipe://./pipe/docker_engine").unwrap(),
            DockerEndpoint::NamedPipe(r"\\.\pipe\docker_engine".to_string())
        );
        assert!(DockerEndpoint::parse("npipe://///").is_err());
        assert!(DockerEndpoint::parse(r"npipe://\\\\").is_err());
        assert!(DockerEndpoint::parse("unix://").is_err());
        assert!(DockerEndpoint::parse("tcp://").is_err());
        assert_eq!(
            DockerEndpoint::parse("tcp://127.0.0.1:2375").unwrap(),
            DockerEndpoint::Tcp("127.0.0.1:2375".to_string())
        );
        assert_eq!(
            DockerEndpoint::parse("http://127.0.0.1:2375/").unwrap(),
            DockerEndpoint::Tcp("127.0.0.1:2375".to_string())
        );
        assert!(DockerEndpoint::parse("ftp://invalid").is_err());
    }

    #[test]
    fn demux_splits_stdout_and_stderr_frames() {
        let mut raw = Vec::new();
        raw.extend_from_slice(&make_frame(1, b"hello "));
        raw.extend_from_slice(&make_frame(2, b"warn\n"));
        raw.extend_from_slice(&make_frame(1, b"world\n"));

        let logs = demux_docker_stream(&raw).unwrap();
        assert_eq!(logs.stdout, b"hello world\n");
        assert_eq!(logs.stderr, b"warn\n");

        assert!(matches!(
            demux_docker_stream(&[1, 0, 0]),
            Err(ToolError::SandboxError(_))
        ));

        // Truncated payload (header declares 10 bytes, only 3 follow).
        let mut trunc_payload = vec![1, 0, 0, 0, 0, 0, 0, 10];
        trunc_payload.extend_from_slice(b"abc");
        assert!(matches!(
            demux_docker_stream(&trunc_payload),
            Err(ToolError::SandboxError(_))
        ));

        // Oversized frame length (u32::MAX) must fail cleanly without overflow or OOM.
        let oversized = vec![1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, b'x'];
        assert!(matches!(
            demux_docker_stream(&oversized),
            Err(ToolError::SandboxError(_))
        ));

        // Zero-length frame and unknown stream type (0 = stdin) are handled cleanly.
        let mut mixed = make_frame(0, b"ignored");
        mixed.extend_from_slice(&make_frame(1, b""));
        mixed.extend_from_slice(&make_frame(2, b"err"));
        let res = demux_docker_stream(&mixed).unwrap();
        assert!(res.stdout.is_empty());
        assert_eq!(res.stderr, b"err");
    }

    #[tokio::test]
    async fn docker_client_encodes_ids_propagates_nonzero_exit_and_cleans_up_on_http_error() {
        let recorded = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorded_srv = Arc::clone(&recorded);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let rec = Arc::clone(&recorded_srv);
                tokio::spawn(async move {
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(
                            TokioIo::new(stream),
                            service_fn(move |req: Request<Incoming>| {
                                let rec_inner = Arc::clone(&rec);
                                async move {
                                    let key = format!(
                                        "{} {}",
                                        req.method(),
                                        req.uri()
                                            .path_and_query()
                                            .map(|pq| pq.as_str())
                                            .unwrap_or("")
                                    );
                                    let body = req
                                        .into_body()
                                        .collect()
                                        .await
                                        .map(|b| b.to_bytes())
                                        .unwrap_or_default();
                                    let body_str = String::from_utf8_lossy(&body);
                                    rec_inner.lock().unwrap().push(key.clone());

                                    let resp = match key.as_str() {
                                        "POST /containers/create" => {
                                            if body_str.contains("fail-start") {
                                                Response::builder()
                                                    .status(StatusCode::CREATED)
                                                    .body(Full::new(Bytes::from_static(
                                                        br#"{"Id":"ctr fail?x=1"}"#,
                                                    )))
                                                    .unwrap()
                                            } else {
                                                Response::builder()
                                                    .status(StatusCode::CREATED)
                                                    .body(Full::new(Bytes::from_static(
                                                        br#"{"Id":"ctr 42#ok"}"#,
                                                    )))
                                                    .unwrap()
                                            }
                                        }
                                        "POST /containers/ctr%2042%23ok/start" => {
                                            Response::builder()
                                                .status(StatusCode::NO_CONTENT)
                                                .body(Full::new(Bytes::new()))
                                                .unwrap()
                                        }
                                        "POST /containers/ctr%2042%23ok/wait" => Response::builder()
                                            .status(StatusCode::OK)
                                            .body(Full::new(Bytes::from_static(
                                                br#"{"StatusCode":42}"#,
                                            )))
                                            .unwrap(),
                                        "GET /containers/ctr%2042%23ok/logs?stdout=true&stderr=true" => {
                                            Response::builder()
                                                .status(StatusCode::OK)
                                                .body(Full::new(Bytes::from(make_frame(
                                                    2,
                                                    b"boom\n",
                                                ))))
                                                .unwrap()
                                        }
                                        "DELETE /containers/ctr%2042%23ok?force=true"
                                        | "DELETE /containers/ctr%20fail%3Fx%3D1?force=true" => {
                                            Response::builder()
                                                .status(StatusCode::NO_CONTENT)
                                                .body(Full::new(Bytes::new()))
                                                .unwrap()
                                        }
                                        "POST /containers/ctr%20fail%3Fx%3D1/start" => {
                                            Response::builder()
                                                .status(StatusCode::INTERNAL_SERVER_ERROR)
                                                .body(Full::new(Bytes::from_static(
                                                    br#"{"message":"oci runtime error"}"#,
                                                )))
                                                .unwrap()
                                        }
                                        _ => Response::builder()
                                            .status(StatusCode::NOT_FOUND)
                                            .body(Full::new(Bytes::from_static(
                                                br#"{"message":"not found"}"#,
                                            )))
                                            .unwrap(),
                                    };
                                    Ok::<_, Infallible>(resp)
                                }
                            }),
                        )
                        .await;
                });
            }
        });

        let client = DockerSandboxClient::new(DockerEndpoint::Tcp(addr.to_string()));

        // Non-zero exit code + URL-encoded container ID.
        let res = client
            .run(&ExecSpec {
                image: "alpine:3.20".to_string(),
                cmd: vec!["false".to_string()],
                working_dir: None,
                env: vec![],
                mounts: vec![],
                network_disabled: true,
                timeout: None,
            })
            .await
            .unwrap();
        assert_eq!(res.exit_code, 42);
        assert_eq!(res.stderr, b"boom\n");

        // HTTP 500 on start maps to SandboxError AND still calls DELETE cleanup.
        let err = client
            .run(&ExecSpec {
                image: "fail-start".to_string(),
                cmd: vec!["true".to_string()],
                working_dir: None,
                env: vec![],
                mounts: vec![],
                network_disabled: true,
                timeout: None,
            })
            .await
            .unwrap_err();
        assert!(
            matches!(err, ToolError::SandboxError(msg) if msg.contains("500") && msg.contains("oci runtime error"))
        );

        let log = recorded.lock().unwrap();
        assert!(log
            .iter()
            .any(|r| r == "DELETE /containers/ctr%20fail%3Fx%3D1?force=true"));

        server.abort();
    }

    async fn mock_engine_handler(
        req: Request<Incoming>,
        recorded: Arc<Mutex<Vec<(String, String)>>>,
    ) -> Result<Response<Full<Bytes>>, Infallible> {
        let method = req.method().as_str().to_string();
        let path_and_query = req
            .uri()
            .path_and_query()
            .map(|pq| pq.as_str().to_string())
            .unwrap_or_default();
        let body = req
            .into_body()
            .collect()
            .await
            .map(|c| c.to_bytes())
            .unwrap_or_default();
        recorded.lock().unwrap().push((
            format!("{method} {path_and_query}"),
            String::from_utf8_lossy(&body).into_owned(),
        ));

        let resp = match (method.as_str(), path_and_query.as_str()) {
            ("GET", "/_ping") => Response::builder()
                .status(StatusCode::OK)
                .body(Full::new(Bytes::from_static(b"OK")))
                .unwrap(),
            ("POST", "/containers/create") => Response::builder()
                .status(StatusCode::CREATED)
                .body(Full::new(Bytes::from_static(br#"{"Id":"ctr-123"}"#)))
                .unwrap(),
            ("POST", "/containers/ctr-123/start") => Response::builder()
                .status(StatusCode::NO_CONTENT)
                .body(Full::new(Bytes::new()))
                .unwrap(),
            ("POST", "/containers/ctr-123/wait") => Response::builder()
                .status(StatusCode::OK)
                .body(Full::new(Bytes::from_static(br#"{"StatusCode":0}"#)))
                .unwrap(),
            ("GET", "/containers/ctr-123/logs?stdout=true&stderr=true") => {
                let mut payload = make_frame(1, b"ok-out\n");
                payload.extend_from_slice(&make_frame(2, b"ok-err\n"));
                Response::builder()
                    .status(StatusCode::OK)
                    .body(Full::new(Bytes::from(payload)))
                    .unwrap()
            }
            ("DELETE", "/containers/ctr-123?force=true") => Response::builder()
                .status(StatusCode::NO_CONTENT)
                .body(Full::new(Bytes::new()))
                .unwrap(),
            _ => Response::builder()
                .status(StatusCode::NOT_FOUND)
                .body(Full::new(Bytes::from_static(
                    br#"{"message":"no such route"}"#,
                )))
                .unwrap(),
        };
        Ok(resp)
    }

    #[tokio::test]
    async fn tcp_mock_engine_round_trip_and_binds_serialization() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_srv = Arc::clone(&recorded);

        let server_task = tokio::spawn(async move {
            for _ in 0..6 {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let rec = Arc::clone(&recorded_srv);
                tokio::spawn(async move {
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(
                            TokioIo::new(stream),
                            service_fn(move |req| mock_engine_handler(req, Arc::clone(&rec))),
                        )
                        .await;
                });
            }
        });

        let client = DockerSandboxClient::new(DockerEndpoint::Tcp(addr.to_string()));
        client.ping().await.unwrap();

        let res = client
            .run(&ExecSpec {
                image: "alpine:3.20".to_string(),
                cmd: vec!["echo".to_string(), "hi".to_string()],
                working_dir: Some("/workspace".to_string()),
                env: vec!["RUST_LOG=info".to_string()],
                mounts: vec![MountSpec {
                    host_path: PathBuf::from("/tmp/harness"),
                    container_path: "/tests".to_string(),
                    mode: MountMode::ReadOnly,
                }],
                network_disabled: true,
                timeout: None,
            })
            .await
            .unwrap();

        assert_eq!(res.exit_code, 0);
        assert_eq!(res.stdout, b"ok-out\n");
        assert_eq!(res.stderr, b"ok-err\n");

        let log = recorded.lock().unwrap();
        let create_body = &log[1].1;
        assert!(create_body.contains(r#""NetworkDisabled":true"#));
        assert!(create_body.contains(r#""NetworkMode":"none""#));
        assert!(create_body.contains("/tests:ro"));

        server_task.abort();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unix_socket_mock_engine_ping_and_missing_socket_error() {
        let tmp = tempfile::TempDir::new().unwrap();
        let sock_path = tmp.path().join("mock-docker.sock");

        // Unreachable socket returns SandboxUnavailable cleanly.
        let missing_client =
            DockerSandboxClient::new(DockerEndpoint::UnixSocket(tmp.path().join("nope.sock")));
        assert!(matches!(
            missing_client.ping().await,
            Err(ToolError::SandboxUnavailable { .. })
        ));

        let listener = tokio::net::UnixListener::bind(&sock_path).unwrap();
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_srv = Arc::clone(&recorded);
        let server_task = tokio::spawn(async move {
            if let Ok((stream, _)) = listener.accept().await {
                let _ = hyper::server::conn::http1::Builder::new()
                    .serve_connection(
                        TokioIo::new(stream),
                        service_fn(move |req| mock_engine_handler(req, Arc::clone(&recorded_srv))),
                    )
                    .await;
            }
        });

        let client = DockerSandboxClient::new(DockerEndpoint::UnixSocket(sock_path));
        client.ping().await.unwrap();
        server_task.abort();
    }

    #[tokio::test]
    async fn timeout_triggers_force_remove_cleanup() {
        let recorded = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorded_srv = Arc::clone(&recorded);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let rec = Arc::clone(&recorded_srv);
                tokio::spawn(async move {
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(
                            TokioIo::new(stream),
                            service_fn(move |req: Request<Incoming>| {
                                let rec_inner = Arc::clone(&rec);
                                async move {
                                    let key = format!(
                                        "{} {}",
                                        req.method(),
                                        req.uri()
                                            .path_and_query()
                                            .map(|pq| pq.as_str())
                                            .unwrap_or("")
                                    );
                                    rec_inner.lock().unwrap().push(key.clone());

                                    let resp = match key.as_str() {
                                        "POST /containers/create" => Response::builder()
                                            .status(StatusCode::CREATED)
                                            .body(Full::new(Bytes::from_static(
                                                br#"{"Id":"ctr-slow"}"#,
                                            )))
                                            .unwrap(),
                                        "POST /containers/ctr-slow/start"
                                        | "DELETE /containers/ctr-slow?force=true" => {
                                            Response::builder()
                                                .status(StatusCode::NO_CONTENT)
                                                .body(Full::new(Bytes::new()))
                                                .unwrap()
                                        }
                                        "POST /containers/ctr-slow/wait" => {
                                            tokio::time::sleep(std::time::Duration::from_secs(5))
                                                .await;
                                            Response::builder()
                                                .status(StatusCode::OK)
                                                .body(Full::new(Bytes::from_static(
                                                    br#"{"StatusCode":0}"#,
                                                )))
                                                .unwrap()
                                        }
                                        _ => Response::builder()
                                            .status(StatusCode::NOT_FOUND)
                                            .body(Full::new(Bytes::new()))
                                            .unwrap(),
                                    };
                                    Ok::<_, Infallible>(resp)
                                }
                            }),
                        )
                        .await;
                });
            }
        });

        let client = DockerSandboxClient::new(DockerEndpoint::Tcp(addr.to_string()));
        let err = client
            .run(&ExecSpec {
                image: "alpine:3.20".to_string(),
                cmd: vec!["sleep".to_string(), "10".to_string()],
                working_dir: None,
                env: vec![],
                mounts: vec![],
                network_disabled: true,
                timeout: Some(std::time::Duration::from_millis(50)),
            })
            .await
            .unwrap_err();

        assert!(matches!(err, ToolError::SandboxTimeout(msg) if msg.contains("ctr-slow")));
        let log = recorded.lock().unwrap();
        assert!(log
            .iter()
            .any(|r| r == "DELETE /containers/ctr-slow?force=true"));

        server.abort();
    }

    #[tokio::test]
    async fn oversized_engine_api_response_is_rejected() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(
                            TokioIo::new(stream),
                            service_fn(move |_req: Request<Incoming>| async move {
                                let payload = vec![b'A'; 1024];
                                Ok::<_, Infallible>(
                                    Response::builder()
                                        .status(StatusCode::OK)
                                        .body(Full::new(Bytes::from(payload)))
                                        .unwrap(),
                                )
                            }),
                        )
                        .await;
                });
            }
        });

        let capped = DockerSandboxClient::new(DockerEndpoint::Tcp(addr.to_string()))
            .with_max_response_bytes(128);
        let err = capped.ping().await.unwrap_err();
        assert!(
            matches!(err, ToolError::SandboxError(msg) if msg.contains("exceeded maximum size"))
        );

        let generous = DockerSandboxClient::new(DockerEndpoint::Tcp(addr.to_string()))
            .with_max_response_bytes(2048);
        generous.ping().await.unwrap();

        server.abort();
    }
}

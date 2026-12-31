use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::stream::{self, StreamExt, TryStreamExt};
use object_store::aws::AmazonS3Builder;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectStore, PutPayload, WriteMultipart};
use thiserror::Error;
use tokio::fs::File;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use uuid::Uuid;
use walkdir::WalkDir;

/// Commit/pointer filenames uploaded sequentially ONLY after all payload files succeed (#440).
/// Ordered by publication precedence so `LATEST` is always written very last.
pub const POINTER_FILENAMES: &[&str] = &[
    "manifest.json",
    "consolidation_manifest.json",
    "dcp_meta.json",
    "COMMIT",
    "LATEST",
];

/// Default concurrent upload/download worker count.
pub const DEFAULT_CONCURRENCY: usize = 8;
/// Default multipart upload threshold (16 MiB).
pub const DEFAULT_MULTIPART_THRESHOLD_BYTES: usize = 16 * 1024 * 1024;
/// Default multipart chunk size (16 MiB).
pub const DEFAULT_MULTIPART_CHUNK_BYTES: usize = 16 * 1024 * 1024;
/// Default bounded retry count for transient object-store errors.
pub const DEFAULT_MAX_RETRIES: usize = 3;

#[derive(Debug, Error)]
pub enum IoError {
    #[error("not a directory: {0}")]
    NotADirectory(String),
    #[error("invalid s3 URI '{0}': {1}")]
    InvalidUri(String, String),
    #[error("validation error: {0}")]
    Validation(String),
    #[error("object store error: {0}")]
    ObjectStore(#[from] object_store::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Split Cloudflare R2 / S3 credentials and endpoint configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct R2Config {
    pub access_key_id: Option<String>,
    pub secret_access_key: Option<String>,
    pub endpoint_url: Option<String>,
    pub region: String,
}

impl R2Config {
    /// Resolve R2 credentials from the process environment.
    pub fn from_env(endpoint_override: Option<String>) -> Self {
        Self::from_env_lookup(|k| std::env::var(k).ok(), endpoint_override)
    }

    /// Resolve R2 credentials using a caller-supplied environment lookup function.
    ///
    /// Precedence matches `src/data/r2_sync.py`:
    /// - Credentials: if either `R2_ACCESS_KEY_ID` or `R2_SECRET_ACCESS_KEY` is non-empty,
    ///   use ONLY `R2_*` credentials and NEVER read `AWS_*` (isolating Software Heritage S3).
    ///   Otherwise fall back to `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`.
    /// - Endpoint: `endpoint_override` -> `R2_ENDPOINT_URL_S3` -> `R2_ENDPOINT`; falls back to
    ///   `AWS_ENDPOINT_URL_S3` -> `AWS_ENDPOINT_URL` ONLY when BOTH `R2_ACCESS_KEY_ID` and
    ///   `R2_SECRET_ACCESS_KEY` are unset (so R2 credentials are never sent to an AWS endpoint).
    /// - Region: `R2_DEFAULT_REGION` if non-empty, else `"auto"`.
    pub fn from_env_lookup<F>(lookup: F, endpoint_override: Option<String>) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let non_empty = |k: &str| lookup(k).filter(|v| !v.is_empty());

        let r2_key = non_empty("R2_ACCESS_KEY_ID");
        let r2_secret = non_empty("R2_SECRET_ACCESS_KEY");
        let has_r2_creds = r2_key.is_some() || r2_secret.is_some();

        let endpoint_url = endpoint_override
            .filter(|v| !v.is_empty())
            .or_else(|| non_empty("R2_ENDPOINT_URL_S3"))
            .or_else(|| non_empty("R2_ENDPOINT"))
            .or_else(|| {
                if has_r2_creds {
                    None
                } else {
                    non_empty("AWS_ENDPOINT_URL_S3").or_else(|| non_empty("AWS_ENDPOINT_URL"))
                }
            });

        let (access_key_id, secret_access_key) = if has_r2_creds {
            (r2_key, r2_secret)
        } else {
            (
                non_empty("AWS_ACCESS_KEY_ID"),
                non_empty("AWS_SECRET_ACCESS_KEY"),
            )
        };

        let region = non_empty("R2_DEFAULT_REGION").unwrap_or_else(|| "auto".to_string());

        Self {
            access_key_id,
            secret_access_key,
            endpoint_url,
            region,
        }
    }
}

/// Parse an `s3://bucket/prefix` URI into `(bucket, normalized_prefix)`.
pub fn parse_s3_uri(uri: &str) -> Result<(String, String), IoError> {
    let rest = uri
        .strip_prefix("s3://")
        .ok_or_else(|| IoError::InvalidUri(uri.to_string(), "expected s3:// scheme".into()))?;
    let mut parts = rest.splitn(2, '/');
    let bucket = parts.next().unwrap_or("").trim();
    if bucket.is_empty() {
        return Err(IoError::InvalidUri(
            uri.to_string(),
            "missing bucket name".into(),
        ));
    }
    let prefix = parts.next().unwrap_or("").trim_matches('/').to_string();
    Ok((bucket.to_string(), prefix))
}

/// Build an `object_store` S3 client explicitly from `R2Config` (never calling `from_env()`).
pub fn build_s3_store(bucket: &str, cfg: &R2Config) -> Result<Arc<dyn ObjectStore>, IoError> {
    let mut builder = AmazonS3Builder::new()
        .with_bucket_name(bucket)
        .with_region(&cfg.region);

    if let Some(ref endpoint) = cfg.endpoint_url {
        let allow_http = endpoint.starts_with("http://");
        builder = builder.with_endpoint(endpoint).with_allow_http(allow_http);
    }
    if let Some(ref key) = cfg.access_key_id {
        builder = builder.with_access_key_id(key);
    }
    if let Some(ref secret) = cfg.secret_access_key {
        builder = builder.with_secret_access_key(secret);
    }

    let store = builder.build()?;
    Ok(Arc::new(store))
}

#[derive(Debug, Clone)]
pub struct UploadOptions {
    pub concurrency: usize,
    pub multipart_threshold_bytes: usize,
    pub multipart_chunk_bytes: usize,
    pub max_retries: usize,
    pub active_slot_only: bool,
    pub retry_base_ms: u64,
}

impl Default for UploadOptions {
    fn default() -> Self {
        Self {
            concurrency: DEFAULT_CONCURRENCY,
            multipart_threshold_bytes: DEFAULT_MULTIPART_THRESHOLD_BYTES,
            multipart_chunk_bytes: DEFAULT_MULTIPART_CHUNK_BYTES,
            max_retries: DEFAULT_MAX_RETRIES,
            active_slot_only: false,
            retry_base_ms: 100,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UploadEntry {
    pub local_path: PathBuf,
    pub rel_posix: String,
    pub depth: usize,
}

fn pointer_rank(filename: &str) -> Option<usize> {
    POINTER_FILENAMES.iter().position(|&p| p == filename)
}

fn read_inactive_slot(local_dir: &Path) -> Option<&'static str> {
    let latest_path = local_dir.join("LATEST");
    let raw = std::fs::read_to_string(latest_path).ok()?;
    match raw.trim() {
        "slot-a" => Some("slot-b"),
        "slot-b" => Some("slot-a"),
        _ => None,
    }
}

/// Partition files under `local_dir` into `(payload_files, pointer_files)`.
///
/// - Skips any path with a component starting with `.tmp-`.
/// - When `active_slot_only == true` and `local_dir/LATEST` names `slot-a` or `slot-b`,
///   skips files under the inactive slot directory.
/// - `payload_files` are sorted lexicographically by posix relative path.
/// - `pointer_files` are sorted by `(pointer_rank, -depth, rel_posix)` so `LATEST` is always last.
pub fn collect_upload_plan(
    local_dir: &Path,
    active_slot_only: bool,
) -> Result<(Vec<UploadEntry>, Vec<UploadEntry>), IoError> {
    if !local_dir.is_dir() {
        return Err(IoError::NotADirectory(local_dir.display().to_string()));
    }

    let active_slot = if active_slot_only {
        read_inactive_slot(local_dir).map(|inactive| {
            if inactive == "slot-a" {
                "slot-b"
            } else {
                "slot-a"
            }
        })
    } else {
        None
    };

    let mut payloads = Vec::new();
    let mut pointers = Vec::new();

    for entry in WalkDir::new(local_dir).into_iter() {
        let entry = entry.map_err(|e| IoError::Io(std::io::Error::other(e.to_string())))?;
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        let rel = path
            .strip_prefix(local_dir)
            .map_err(|e| IoError::Validation(e.to_string()))?;

        let mut parts: Vec<String> = Vec::new();
        let mut skip = false;
        for comp in rel.components() {
            let s = comp.as_os_str().to_string_lossy().to_string();
            if s.starts_with(".tmp-") {
                skip = true;
                break;
            }
            parts.push(s);
        }
        if skip || parts.is_empty() {
            continue;
        }

        if let Some(active) = active_slot {
            let is_top_pointer = parts.len() == 1 && pointer_rank(&parts[0]).is_some();
            if parts[0] != active && !is_top_pointer {
                continue;
            }
        }

        let rel_posix = parts.join("/");
        let depth = parts.len();
        let filename = parts.last().map(|s| s.as_str()).unwrap_or("");
        let item = UploadEntry {
            local_path: path.to_path_buf(),
            rel_posix,
            depth,
        };
        if pointer_rank(filename).is_some() {
            pointers.push(item);
        } else {
            payloads.push(item);
        }
    }

    payloads.sort_by(|a, b| a.rel_posix.cmp(&b.rel_posix));
    pointers.sort_by(|a, b| {
        let a_name = a.rel_posix.rsplit('/').next().unwrap_or("");
        let b_name = b.rel_posix.rsplit('/').next().unwrap_or("");
        let a_rank = pointer_rank(a_name).unwrap_or(usize::MAX);
        let b_rank = pointer_rank(b_name).unwrap_or(usize::MAX);
        (a_rank, std::cmp::Reverse(a.depth), &a.rel_posix).cmp(&(
            b_rank,
            std::cmp::Reverse(b.depth),
            &b.rel_posix,
        ))
    });

    Ok((payloads, pointers))
}

fn join_object_path(prefix: &str, rel_posix: &str) -> Result<ObjectPath, IoError> {
    let full = if prefix.is_empty() {
        rel_posix.to_string()
    } else {
        format!(
            "{}/{}",
            prefix.trim_matches('/'),
            rel_posix.trim_start_matches('/')
        )
    };
    ObjectPath::parse(&full).map_err(|e| IoError::InvalidUri(full, e.to_string()))
}

fn format_remote_path(bucket: &str, prefix: &str, rel_posix: &str) -> String {
    if prefix.is_empty() {
        format!("{bucket}/{rel_posix}")
    } else {
        format!("{bucket}/{prefix}/{rel_posix}")
    }
}

async fn upload_single_file_once(
    store: &Arc<dyn ObjectStore>,
    local_path: &Path,
    obj_path: &ObjectPath,
    multipart_threshold_bytes: usize,
    multipart_chunk_bytes: usize,
) -> Result<(), IoError> {
    let meta = tokio::fs::metadata(local_path).await?;
    let file_len = meta.len() as usize;

    if file_len >= multipart_threshold_bytes && multipart_chunk_bytes > 0 {
        let upload = store.put_multipart(obj_path).await?;
        let mut writer = WriteMultipart::new_with_chunk_size(upload, multipart_chunk_bytes);
        let mut file = File::open(local_path).await?;
        let mut buf = vec![0u8; multipart_chunk_bytes.clamp(64 * 1024, 4 * 1024 * 1024)];
        loop {
            let n = file.read(&mut buf).await?;
            if n == 0 {
                break;
            }
            writer.write(&buf[..n]);
        }
        writer.finish().await?;
    } else {
        let data = tokio::fs::read(local_path).await?;
        store
            .put(obj_path, PutPayload::from_bytes(Bytes::from(data)))
            .await?;
    }
    Ok(())
}

async fn upload_single_file_with_retry(
    store: Arc<dyn ObjectStore>,
    local_path: PathBuf,
    obj_path: ObjectPath,
    multipart_threshold_bytes: usize,
    multipart_chunk_bytes: usize,
    max_retries: usize,
    retry_base_ms: u64,
) -> Result<(), IoError> {
    let mut attempt = 0usize;
    loop {
        match upload_single_file_once(
            &store,
            &local_path,
            &obj_path,
            multipart_threshold_bytes,
            multipart_chunk_bytes,
        )
        .await
        {
            Ok(()) => return Ok(()),
            Err(err) => {
                if attempt >= max_retries {
                    return Err(err);
                }
                let delay_ms = retry_base_ms.saturating_mul(1u64 << attempt.min(6));
                if delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                }
                attempt += 1;
            }
        }
    }
}

/// Upload a local directory to an `ObjectStore` with concurrent multipart payloads and
/// strict sequential pointer-last publication (#440).
pub async fn upload_dir_to_store(
    store: Arc<dyn ObjectStore>,
    bucket: &str,
    prefix: &str,
    local_dir: &Path,
    options: UploadOptions,
) -> Result<Vec<String>, IoError> {
    let (payloads, pointers) = collect_upload_plan(local_dir, options.active_slot_only)?;
    let concurrency = options.concurrency.max(1);

    // Phase 1: Upload all non-pointer payload files concurrently.
    let mut payload_tasks = Vec::with_capacity(payloads.len());
    for entry in &payloads {
        let obj_path = join_object_path(prefix, &entry.rel_posix)?;
        payload_tasks.push((entry.local_path.clone(), entry.rel_posix.clone(), obj_path));
    }

    let store_ref = Arc::clone(&store);
    let threshold = options.multipart_threshold_bytes;
    let chunk_size = options.multipart_chunk_bytes;
    let max_retries = options.max_retries;
    let retry_base_ms = options.retry_base_ms;

    let completed_payloads: Vec<String> = stream::iter(payload_tasks)
        .map(|(local_path, rel_posix, obj_path)| {
            let s = Arc::clone(&store_ref);
            async move {
                upload_single_file_with_retry(
                    s,
                    local_path,
                    obj_path,
                    threshold,
                    chunk_size,
                    max_retries,
                    retry_base_ms,
                )
                .await?;
                Ok::<String, IoError>(rel_posix)
            }
        })
        .buffer_unordered(concurrency)
        .try_collect()
        .await?;

    // Preserve deterministic sorted return order for payloads.
    let completed_set: HashMap<&str, ()> = completed_payloads
        .iter()
        .map(|s| (s.as_str(), ()))
        .collect();
    let mut written: Vec<String> = Vec::with_capacity(payloads.len() + pointers.len());
    for entry in &payloads {
        if completed_set.contains_key(entry.rel_posix.as_str()) {
            written.push(format_remote_path(bucket, prefix, &entry.rel_posix));
        }
    }

    // Phase 2: Only after EVERY payload upload has succeeded, upload pointer/commit markers
    // sequentially in strict precedence order (`LATEST` very last).
    for entry in &pointers {
        let obj_path = join_object_path(prefix, &entry.rel_posix)?;
        upload_single_file_with_retry(
            Arc::clone(&store),
            entry.local_path.clone(),
            obj_path,
            threshold,
            chunk_size,
            max_retries,
            retry_base_ms,
        )
        .await?;
        written.push(format_remote_path(bucket, prefix, &entry.rel_posix));
    }

    Ok(written)
}

/// Download all objects under `prefix` from `store` into `local_dir` concurrently via atomic `.tmp-*` rename.
pub async fn download_dir_from_store(
    store: Arc<dyn ObjectStore>,
    prefix: &str,
    local_dir: &Path,
    concurrency: usize,
    max_retries: usize,
    retry_base_ms: u64,
) -> Result<Vec<String>, IoError> {
    let prefix_path = if prefix.is_empty() {
        None
    } else {
        Some(
            ObjectPath::parse(prefix)
                .map_err(|e| IoError::InvalidUri(prefix.to_string(), e.to_string()))?,
        )
    };

    let mut metas: Vec<ObjectPath> = store
        .list(prefix_path.as_ref())
        .map_ok(|m| m.location)
        .try_collect()
        .await?;
    metas.sort();

    let norm_prefix = prefix.trim_matches('/').to_string();
    let mut tasks: Vec<(ObjectPath, PathBuf)> = Vec::with_capacity(metas.len());
    for loc in metas {
        let loc_str = loc.as_ref();
        let rel = if norm_prefix.is_empty() {
            loc_str.trim_start_matches('/')
        } else if let Some(stripped) = loc_str.strip_prefix(&format!("{norm_prefix}/")) {
            stripped
        } else {
            // Skip exact prefix markers and sibling keys outside `{norm_prefix}/`.
            continue;
        };
        if rel.is_empty() {
            continue;
        }
        let rel_path = Path::new(rel);
        if !rel_path
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
        {
            return Err(IoError::Validation(format!(
                "refusing unsafe remote object key with non-normal path component: '{loc_str}'"
            )));
        }
        let dst = local_dir.join(rel_path);
        tasks.push((loc, dst));
    }

    let concurrency = concurrency.max(1);
    let mut downloaded: Vec<String> = stream::iter(tasks)
        .map(|(loc, dst)| {
            let s = Arc::clone(&store);
            async move {
                download_single_object_with_retry(s, loc, &dst, max_retries, retry_base_ms).await?;
                Ok::<String, IoError>(dst.display().to_string())
            }
        })
        .buffer_unordered(concurrency)
        .try_collect()
        .await?;

    downloaded.sort();
    Ok(downloaded)
}

async fn download_single_object_with_retry(
    store: Arc<dyn ObjectStore>,
    loc: ObjectPath,
    dst: &Path,
    max_retries: usize,
    retry_base_ms: u64,
) -> Result<(), IoError> {
    if let Some(parent) = dst.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let parent = dst.parent().unwrap_or_else(|| Path::new("."));
    let fname = dst
        .file_name()
        .map(|f| f.to_string_lossy().to_string())
        .unwrap_or_else(|| "obj".to_string());

    let mut attempt = 0usize;
    loop {
        let tmp_path = parent.join(format!(".tmp-{fname}-{}", Uuid::new_v4().simple()));
        let res = async {
            let get_res = store.get(&loc).await?;
            let mut byte_stream = get_res.into_stream();
            let mut file = File::create(&tmp_path).await?;
            while let Some(chunk) = byte_stream.next().await {
                let bytes = chunk?;
                file.write_all(&bytes).await?;
            }
            file.flush().await?;
            drop(file);
            tokio::fs::rename(&tmp_path, dst).await?;
            Ok::<(), IoError>(())
        }
        .await;

        match res {
            Ok(()) => return Ok(()),
            Err(err) => {
                let _ = tokio::fs::remove_file(&tmp_path).await;
                if attempt >= max_retries {
                    return Err(err);
                }
                let delay_ms = retry_base_ms.saturating_mul(1u64 << attempt.min(6));
                if delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                }
                attempt += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use futures_util::stream::BoxStream;
    use object_store::memory::InMemory;
    use object_store::{
        GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, PutMultipartOpts,
        PutOptions, PutResult,
    };
    use std::fmt::{Display, Formatter};
    use std::sync::Mutex;

    /// ObjectStore wrapper that records upload order and injects failures for matching paths.
    #[derive(Debug)]
    struct FaultInjectStore {
        inner: Arc<InMemory>,
        fail_suffix: Option<String>,
        recorded_puts: Arc<Mutex<Vec<String>>>,
    }

    impl FaultInjectStore {
        fn new(fail_suffix: Option<&str>) -> Self {
            Self {
                inner: Arc::new(InMemory::new()),
                fail_suffix: fail_suffix.map(|s| s.to_string()),
                recorded_puts: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn should_fail(&self, location: &ObjectPath) -> bool {
            self.fail_suffix
                .as_ref()
                .is_some_and(|suffix| location.as_ref().ends_with(suffix))
        }
    }

    impl Display for FaultInjectStore {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "FaultInjectStore")
        }
    }

    #[async_trait]
    impl ObjectStore for FaultInjectStore {
        async fn put_opts(
            &self,
            location: &ObjectPath,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.recorded_puts
                .lock()
                .unwrap()
                .push(location.as_ref().to_string());
            if self.should_fail(location) {
                return Err(object_store::Error::Generic {
                    store: "fault-inject",
                    source: Box::new(std::io::Error::other("injected payload failure")),
                });
            }
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &ObjectPath,
            opts: PutMultipartOpts,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.recorded_puts
                .lock()
                .unwrap()
                .push(location.as_ref().to_string());
            if self.should_fail(location) {
                return Err(object_store::Error::Generic {
                    store: "fault-inject",
                    source: Box::new(std::io::Error::other("injected multipart failure")),
                });
            }
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &ObjectPath,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.inner.get_opts(location, options).await
        }

        async fn delete(&self, location: &ObjectPath) -> object_store::Result<()> {
            self.inner.delete(location).await
        }

        fn list(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> BoxStream<'_, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy(&self, from: &ObjectPath, to: &ObjectPath) -> object_store::Result<()> {
            self.inner.copy(from, to).await
        }

        async fn copy_if_not_exists(
            &self,
            from: &ObjectPath,
            to: &ObjectPath,
        ) -> object_store::Result<()> {
            self.inner.copy_if_not_exists(from, to).await
        }
    }

    #[test]
    fn r2_credentials_isolate_from_aws() {
        let mut env = HashMap::new();
        env.insert("R2_ACCESS_KEY_ID", "r2-key");
        env.insert("R2_SECRET_ACCESS_KEY", "r2-secret");
        env.insert("R2_ENDPOINT_URL_S3", "https://acc.r2.cloudflarestorage.com");
        env.insert("AWS_ACCESS_KEY_ID", "aws-swh-key");
        env.insert("AWS_SECRET_ACCESS_KEY", "aws-swh-secret");
        env.insert("AWS_ENDPOINT_URL_S3", "https://s3.amazonaws.com");
        env.insert("AWS_DEFAULT_REGION", "us-east-1");

        let cfg = R2Config::from_env_lookup(|k| env.get(k).map(|v| v.to_string()), None);
        assert_eq!(cfg.access_key_id.as_deref(), Some("r2-key"));
        assert_eq!(cfg.secret_access_key.as_deref(), Some("r2-secret"));
        assert_eq!(
            cfg.endpoint_url.as_deref(),
            Some("https://acc.r2.cloudflarestorage.com")
        );
        assert_eq!(cfg.region, "auto");
    }

    #[test]
    fn r2_credentials_fallback_to_aws_when_r2_unset() {
        let mut env = HashMap::new();
        env.insert("AWS_ACCESS_KEY_ID", "aws-key");
        env.insert("AWS_SECRET_ACCESS_KEY", "aws-secret");
        env.insert("AWS_ENDPOINT_URL", "https://custom.endpoint");

        let cfg = R2Config::from_env_lookup(|k| env.get(k).map(|v| v.to_string()), None);
        assert_eq!(cfg.access_key_id.as_deref(), Some("aws-key"));
        assert_eq!(cfg.secret_access_key.as_deref(), Some("aws-secret"));
        assert_eq!(cfg.endpoint_url.as_deref(), Some("https://custom.endpoint"));
        assert_eq!(cfg.region, "auto");
    }

    #[test]
    fn parse_s3_uri_handles_prefix_and_errors() {
        assert_eq!(
            parse_s3_uri("s3://gorgon-training/ckpt/mvp/").unwrap(),
            ("gorgon-training".into(), "ckpt/mvp".into())
        );
        assert_eq!(
            parse_s3_uri("s3://gorgon-training").unwrap(),
            ("gorgon-training".into(), "".into())
        );
        assert!(parse_s3_uri("memory://bucket/path").is_err());
        assert!(parse_s3_uri("s3:///no-bucket").is_err());
    }

    #[tokio::test]
    async fn upload_dir_pointer_last_ordering_and_skips_tmp() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        std::fs::create_dir_all(root.join("slot-a")).unwrap();
        std::fs::create_dir_all(root.join("slot-b")).unwrap();
        std::fs::write(root.join("LATEST"), "slot-b\n").unwrap();
        std::fs::write(root.join("COMMIT"), "step=42\n").unwrap();
        std::fs::write(root.join("manifest.json"), "{}").unwrap();
        std::fs::write(root.join("consolidation_manifest.json"), "{}").unwrap();
        std::fs::write(root.join("dcp_meta.json"), "{}").unwrap();
        std::fs::write(root.join("slot-a/weights.safetensors"), vec![7u8; 4096]).unwrap();
        std::fs::write(root.join("slot-b/state.bin"), vec![9u8; 4096]).unwrap();
        std::fs::write(root.join(".tmp-partial"), b"ignore").unwrap();

        let store = Arc::new(FaultInjectStore::new(None));
        let recorded = Arc::clone(&store.recorded_puts);
        let opts = UploadOptions {
            concurrency: 4,
            multipart_threshold_bytes: 1024, // exercise real multipart upload
            multipart_chunk_bytes: 1024,
            max_retries: 1,
            active_slot_only: false,
            retry_base_ms: 0,
        };

        let written = upload_dir_to_store(store, "gorgon", "ckpt/mvp", root, opts)
            .await
            .unwrap();
        assert!(!written.iter().any(|p| p.contains(".tmp-")));

        let puts = recorded.lock().unwrap().clone();
        // Last 5 puts MUST be the pointer files in strict precedence order.
        let tail: Vec<&str> = puts[puts.len() - 5..].iter().map(|s| s.as_str()).collect();
        assert_eq!(
            tail,
            vec![
                "ckpt/mvp/manifest.json",
                "ckpt/mvp/consolidation_manifest.json",
                "ckpt/mvp/dcp_meta.json",
                "ckpt/mvp/COMMIT",
                "ckpt/mvp/LATEST",
            ]
        );
    }

    #[tokio::test]
    async fn upload_dir_fault_injection_blocks_all_pointers() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        std::fs::create_dir_all(root.join("slot-a")).unwrap();
        std::fs::create_dir_all(root.join("slot-b")).unwrap();
        std::fs::write(root.join("LATEST"), "slot-b\n").unwrap();
        std::fs::write(root.join("COMMIT"), "step=99\n").unwrap();
        std::fs::write(root.join("manifest.json"), "{}").unwrap();
        std::fs::write(root.join("consolidation_manifest.json"), "{}").unwrap();
        std::fs::write(root.join("dcp_meta.json"), "{}").unwrap();
        std::fs::write(root.join("slot-a/weights.safetensors"), b"ok").unwrap();
        std::fs::write(root.join("slot-b/state.bin"), vec![1u8; 2048]).unwrap();

        let store = Arc::new(FaultInjectStore::new(Some("slot-b/state.bin")));
        let inner = Arc::clone(&store.inner);
        let opts = UploadOptions {
            concurrency: 2,
            multipart_threshold_bytes: 512,
            multipart_chunk_bytes: 512,
            max_retries: 1,
            active_slot_only: false,
            retry_base_ms: 0,
        };

        let err = upload_dir_to_store(store, "gorgon", "ckpt/fail", root, opts)
            .await
            .expect_err("expected injected payload failure");
        assert!(err.to_string().contains("injected"));

        // Verify NONE of the pointer files were uploaded to the store.
        for marker in POINTER_FILENAMES {
            let p = ObjectPath::from(format!("ckpt/fail/{marker}"));
            assert!(
                inner.get(&p).await.is_err(),
                "pointer marker {marker} must NOT be uploaded after payload failure"
            );
        }
    }

    #[tokio::test]
    async fn upload_dir_active_slot_only_skips_inactive_slot() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        std::fs::create_dir_all(root.join("slot-a")).unwrap();
        std::fs::create_dir_all(root.join("slot-b")).unwrap();
        std::fs::write(root.join("LATEST"), "slot-b\n").unwrap();
        std::fs::write(root.join("slot-a/old.bin"), b"stale").unwrap();
        std::fs::write(root.join("slot-b/new.bin"), b"fresh").unwrap();

        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let opts = UploadOptions {
            active_slot_only: true,
            retry_base_ms: 0,
            ..UploadOptions::default()
        };
        let written = upload_dir_to_store(Arc::clone(&store), "gorgon", "ckpt", root, opts)
            .await
            .unwrap();
        assert_eq!(
            written,
            vec!["gorgon/ckpt/slot-b/new.bin", "gorgon/ckpt/LATEST"]
        );

        // Roundtrip download check
        let out = tempfile::tempdir().unwrap();
        let got = download_dir_from_store(store, "ckpt", out.path(), 4, 1, 0)
            .await
            .unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(
            std::fs::read(out.path().join("slot-b/new.bin")).unwrap(),
            b"fresh"
        );
        assert_eq!(
            std::fs::read_to_string(out.path().join("LATEST")).unwrap(),
            "slot-b\n"
        );
    }

    #[test]
    fn r2_config_empty_strings_and_active_slot_edge_cases() {
        // Empty R2_* falls back to AWS_*
        let mut env = HashMap::new();
        env.insert("R2_ACCESS_KEY_ID", "");
        env.insert("R2_SECRET_ACCESS_KEY", "");
        env.insert("AWS_ACCESS_KEY_ID", "aws-k");
        env.insert("AWS_SECRET_ACCESS_KEY", "aws-s");
        let cfg = R2Config::from_env_lookup(|k| env.get(k).map(|v| v.to_string()), None);
        assert_eq!(cfg.access_key_id.as_deref(), Some("aws-k"));
        assert_eq!(cfg.secret_access_key.as_deref(), Some("aws-s"));

        // Partial R2_* (key set, secret empty) MUST NOT leak AWS_SECRET_ACCESS_KEY
        // and MUST NOT fall back to AWS_ENDPOINT_URL* when R2_ENDPOINT* is unset.
        env.insert("R2_ACCESS_KEY_ID", "r2-only-k");
        env.insert("AWS_ENDPOINT_URL_S3", "https://s3.amazonaws.com");
        env.insert("AWS_ENDPOINT_URL", "https://aws-fallback.example");
        let cfg = R2Config::from_env_lookup(|k| env.get(k).map(|v| v.to_string()), None);
        assert_eq!(cfg.access_key_id.as_deref(), Some("r2-only-k"));
        assert_eq!(cfg.secret_access_key, None);
        assert_eq!(cfg.endpoint_url, None);

        // Explicit endpoint_override still works even when R2_* creds are set without R2_ENDPOINT*.
        let cfg_override = R2Config::from_env_lookup(
            |k| env.get(k).map(|v| v.to_string()),
            Some("https://explicit.r2.cloudflarestorage.com".into()),
        );
        assert_eq!(
            cfg_override.endpoint_url.as_deref(),
            Some("https://explicit.r2.cloudflarestorage.com")
        );

        // active_slot_only with valid LATEST restricts uploads strictly to active slot + LATEST
        // (excluding inactive slot, r2_cache/, and live telemetry files).
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        std::fs::create_dir_all(root.join("slot-a")).unwrap();
        std::fs::create_dir_all(root.join("slot-b")).unwrap();
        std::fs::create_dir_all(root.join("r2_cache")).unwrap();
        std::fs::write(root.join("slot-a/weights.safetensors"), b"a").unwrap();
        std::fs::write(root.join("slot-b/weights.safetensors"), b"b").unwrap();
        std::fs::write(root.join("r2_cache/shard_000000.bin"), b"shard").unwrap();
        std::fs::write(root.join("metrics.jsonl"), b"{}\n").unwrap();
        std::fs::write(root.join("LATEST"), b"slot-a\n").unwrap();
        let (payloads, pointers) = collect_upload_plan(root, true).unwrap();
        let rels: Vec<&str> = payloads
            .iter()
            .chain(pointers.iter())
            .map(|e| e.rel_posix.as_str())
            .collect();
        assert_eq!(rels, vec!["slot-a/weights.safetensors", "LATEST"]);

        // active_slot_only with missing LATEST or invalid LATEST uploads both slots
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        std::fs::create_dir_all(root.join("slot-a/nested")).unwrap();
        std::fs::create_dir_all(root.join("slot-b/nested")).unwrap();
        std::fs::write(root.join("slot-a/nested/a.bin"), b"a").unwrap();
        std::fs::write(root.join("slot-b/nested/b.bin"), b"b").unwrap();

        let (payloads, _) = collect_upload_plan(root, true).unwrap();
        assert_eq!(payloads.len(), 2);

        std::fs::write(root.join("LATEST"), "invalid-slot\n").unwrap();
        let (payloads, pointers) = collect_upload_plan(root, true).unwrap();
        assert_eq!(payloads.len(), 2);
        assert_eq!(pointers.len(), 1);
    }
}

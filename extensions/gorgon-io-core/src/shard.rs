use std::fs::File as StdFile;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::stream::{self, StreamExt};
use memmap2::{Mmap, MmapOptions};
use object_store::path::Path as ObjectPath;
use object_store::ObjectStore;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use uuid::Uuid;

use crate::r2::IoError;

/// Default HTTP range-GET chunk size for parallel shard prefetching (16 MiB).
pub const DEFAULT_RANGE_CHUNK_BYTES: usize = 16 * 1024 * 1024;
/// Default concurrent range-GET requests per shard.
pub const DEFAULT_RANGE_CONCURRENCY: usize = 8;

/// Supported packed token shard dtypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShardDtype {
    Uint16,
    Uint32,
    Int32,
    Int64,
}

impl ShardDtype {
    pub fn parse(name: &str) -> Result<Self, IoError> {
        match name {
            "uint16" | "<u2" => Ok(Self::Uint16),
            "uint32" | "<u4" => Ok(Self::Uint32),
            "int32" | "<i4" => Ok(Self::Int32),
            "int64" | "<i8" => Ok(Self::Int64),
            other => Err(IoError::Validation(format!(
                "unsupported shard dtype '{other}'"
            ))),
        }
    }

    pub const fn itemsize(self) -> usize {
        match self {
            Self::Uint16 => 2,
            Self::Uint32 | Self::Int32 => 4,
            Self::Int64 => 8,
        }
    }
}

/// Read an entire object into memory with bounded retries (e.g. `manifest.json`).
pub async fn read_object_bytes_from_store(
    store: Arc<dyn ObjectStore>,
    obj_path: &ObjectPath,
    max_retries: usize,
    retry_base_ms: u64,
) -> Result<Vec<u8>, IoError> {
    let mut attempt = 0usize;
    loop {
        match store.get(obj_path).await {
            Ok(res) => match res.bytes().await {
                Ok(b) => return Ok(b.to_vec()),
                Err(e) if attempt < max_retries => {
                    let delay_ms = retry_base_ms.saturating_mul(1u64 << attempt.min(6));
                    if delay_ms > 0 {
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    }
                    attempt += 1;
                    let _ = e;
                }
                Err(e) => return Err(IoError::ObjectStore(e)),
            },
            Err(e) if attempt < max_retries => {
                let delay_ms = retry_base_ms.saturating_mul(1u64 << attempt.min(6));
                if delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                }
                attempt += 1;
                let _ = e;
            }
            Err(e) => return Err(IoError::ObjectStore(e)),
        }
    }
}

async fn get_range_with_retry(
    store: Arc<dyn ObjectStore>,
    obj_path: ObjectPath,
    range: Range<usize>,
    max_retries: usize,
    retry_base_ms: u64,
) -> Result<Bytes, IoError> {
    let mut attempt = 0usize;
    loop {
        match store.get_range(&obj_path, range.clone()).await {
            Ok(bytes) => return Ok(bytes),
            Err(err) => {
                if attempt >= max_retries {
                    return Err(IoError::ObjectStore(err));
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

async fn head_with_retry(
    store: &Arc<dyn ObjectStore>,
    obj_path: &ObjectPath,
    max_retries: usize,
    retry_base_ms: u64,
) -> Result<object_store::ObjectMeta, IoError> {
    let mut attempt = 0usize;
    loop {
        match store.head(obj_path).await {
            Ok(meta) => return Ok(meta),
            Err(err) => {
                if attempt >= max_retries {
                    return Err(IoError::ObjectStore(err));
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

/// Download a shard object into `dst_path` via concurrent ordered HTTP range GETs,
/// computing SHA-256 in a single streaming pass before atomic rename.
#[allow(clippy::too_many_arguments)]
pub async fn download_shard_from_store(
    store: Arc<dyn ObjectStore>,
    obj_path: &ObjectPath,
    dst_path: &Path,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
    range_chunk_bytes: usize,
    concurrency: usize,
    max_retries: usize,
    retry_base_ms: u64,
) -> Result<(u64, String), IoError> {
    let meta = head_with_retry(&store, obj_path, max_retries, retry_base_ms).await?;
    let total_size = meta.size as u64;

    if let Some(exp_size) = expected_size {
        if total_size != exp_size {
            return Err(IoError::Validation(format!(
                "Shard {} size mismatch: expected {exp_size} bytes, got {total_size}",
                obj_path.as_ref()
            )));
        }
    }

    if let Some(parent) = dst_path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let parent = dst_path.parent().unwrap_or_else(|| Path::new("."));
    let fname = dst_path
        .file_name()
        .map(|f| f.to_string_lossy().to_string())
        .unwrap_or_else(|| "shard.bin".to_string());
    let tmp_path = parent.join(format!(".tmp-{fname}-{}", Uuid::new_v4().simple()));

    let result: Result<(u64, String), IoError> = async {
        let mut out_file = tokio::fs::File::create(&tmp_path).await?;
        let mut hasher = Sha256::new();
        let mut written: u64 = 0;

        if range_chunk_bytes > 0 && total_size > range_chunk_bytes as u64 {
            let chunk = range_chunk_bytes;
            let total_usize = total_size as usize;
            let mut ranges = Vec::with_capacity(total_usize.div_ceil(chunk));
            let mut offset = 0usize;
            while offset < total_usize {
                let end = (offset + chunk).min(total_usize);
                ranges.push(offset..end);
                offset = end;
            }

            let workers = concurrency.max(1);
            let mut range_stream = stream::iter(ranges)
                .map(|r| {
                    let s = Arc::clone(&store);
                    let p = obj_path.clone();
                    async move { get_range_with_retry(s, p, r, max_retries, retry_base_ms).await }
                })
                .buffered(workers);

            while let Some(chunk_res) = range_stream.next().await {
                let bytes = chunk_res?;
                hasher.update(&bytes);
                out_file.write_all(&bytes).await?;
                written += bytes.len() as u64;
            }
        } else {
            let bytes = read_object_bytes_from_store(
                Arc::clone(&store),
                obj_path,
                max_retries,
                retry_base_ms,
            )
            .await?;
            hasher.update(&bytes);
            out_file.write_all(&bytes).await?;
            written += bytes.len() as u64;
        }

        out_file.flush().await?;
        drop(out_file);

        if let Some(exp_size) = expected_size {
            if written != exp_size {
                return Err(IoError::Validation(format!(
                    "Shard {} size mismatch: expected {exp_size} bytes, got {written}",
                    obj_path.as_ref()
                )));
            }
        }

        let actual_sha = hex::encode(hasher.finalize());
        if let Some(exp_sha) = expected_sha256 {
            if actual_sha != exp_sha {
                return Err(IoError::Validation(format!(
                    "Shard {} SHA-256 mismatch: expected {exp_sha}, got {actual_sha}",
                    obj_path.as_ref()
                )));
            }
        }

        tokio::fs::rename(&tmp_path, dst_path).await?;
        Ok((written, actual_sha))
    }
    .await;

    if result.is_err() {
        let _ = tokio::fs::remove_file(&tmp_path).await;
    }
    result
}

/// Convenience wrapper to fetch a small S3/R2 object (e.g. `manifest.json`) by `s3://` URI.
pub async fn read_s3_uri_bytes(
    uri: &str,
    cfg: Option<crate::r2::R2Config>,
    max_retries: usize,
    retry_base_ms: u64,
) -> Result<Vec<u8>, IoError> {
    let (bucket, key) = crate::r2::parse_s3_uri(uri)?;
    let r2_cfg = match cfg {
        Some(c) => c,
        None => crate::r2::R2Config::from_env(None),
    };
    let store = crate::r2::build_s3_store(&bucket, &r2_cfg)?;
    let obj_path = ObjectPath::from(key);
    read_object_bytes_from_store(store, &obj_path, max_retries, retry_base_ms).await
}

/// Convenience wrapper to stream-download an S3/R2 shard by `s3://` URI into `dst_path`.
#[allow(clippy::too_many_arguments)]
pub async fn download_s3_uri_to_file(
    uri: &str,
    dst_path: &Path,
    cfg: Option<crate::r2::R2Config>,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
    range_chunk_bytes: usize,
    concurrency: usize,
    max_retries: usize,
    retry_base_ms: u64,
) -> Result<(u64, String), IoError> {
    let (bucket, key) = crate::r2::parse_s3_uri(uri)?;
    let r2_cfg = match cfg {
        Some(c) => c,
        None => crate::r2::R2Config::from_env(None),
    };
    let store = crate::r2::build_s3_store(&bucket, &r2_cfg)?;
    let obj_path = ObjectPath::from(key);
    download_shard_from_store(
        store,
        &obj_path,
        dst_path,
        expected_size,
        expected_sha256,
        range_chunk_bytes,
        concurrency,
        max_retries,
        retry_base_ms,
    )
    .await
}

/// Memory-mapped read-only token shard for zero-copy batch extraction.
pub struct MmapShard {
    mmap: Option<Mmap>,
    dtype: ShardDtype,
    n_tokens: usize,
}

impl MmapShard {
    pub fn open(path: &Path, dtype: ShardDtype, n_tokens: usize) -> Result<Self, IoError> {
        if n_tokens == 0 {
            return Err(IoError::Validation(
                "n_tokens must be >= 1 for MmapShard".into(),
            ));
        }
        let file = StdFile::open(path)?;
        let expected_bytes = n_tokens
            .checked_mul(dtype.itemsize())
            .ok_or_else(|| IoError::Validation("shard size overflow".into()))?;
        let actual_bytes = file.metadata()?.len() as usize;
        if actual_bytes < expected_bytes {
            return Err(IoError::Validation(format!(
                "shard {} too short: expected at least {expected_bytes} bytes, got {actual_bytes}",
                path.display()
            )));
        }
        // SAFETY: The shard file is immutable once atomically renamed into the local cache
        // and is pinned in `R2ShardStreamLoader._pinned_shards` for the lifetime of this map.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        Ok(Self {
            mmap: Some(mmap),
            dtype,
            n_tokens,
        })
    }

    pub fn close(&mut self) {
        self.mmap = None;
    }

    #[inline]
    fn read_token(bytes: &[u8], dtype: ShardDtype, idx: usize) -> i64 {
        let itemsize = dtype.itemsize();
        let off = idx * itemsize;
        match dtype {
            ShardDtype::Uint16 => u16::from_le_bytes([bytes[off], bytes[off + 1]]) as i64,
            ShardDtype::Uint32 => {
                u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                    as i64
            }
            ShardDtype::Int32 => {
                i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                    as i64
            }
            ShardDtype::Int64 => i64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]),
        }
    }

    /// Extract `(inputs, targets)` directly into pre-allocated `(batch_size * seq_len)` slices.
    pub fn fill_batch_into(
        &self,
        chunk_indices: &[usize],
        stride: usize,
        vocab_size: Option<i64>,
        inputs: &mut [i64],
        targets: &mut [i64],
    ) -> Result<(), IoError> {
        if stride < 2 {
            return Err(IoError::Validation(format!(
                "stride must be >= 2 (seq_len + 1), got {stride}"
            )));
        }
        let seq_len = stride - 1;
        let expected_elems = chunk_indices.len() * seq_len;
        if inputs.len() != expected_elems || targets.len() != expected_elems {
            return Err(IoError::Validation(format!(
                "output slice length mismatch: expected {expected_elems}"
            )));
        }
        let mmap = self
            .mmap
            .as_ref()
            .ok_or_else(|| IoError::Validation("MmapShard is closed".into()))?;
        let bytes = &mmap[..];

        for (row, &c_idx) in chunk_indices.iter().enumerate() {
            let start = c_idx
                .checked_mul(stride)
                .ok_or_else(|| IoError::Validation("chunk offset overflow".into()))?;
            let end = start
                .checked_add(stride)
                .ok_or_else(|| IoError::Validation("chunk end overflow".into()))?;
            if end > self.n_tokens {
                return Err(IoError::Validation(format!(
                    "chunk {c_idx} (tokens {start}..{end}) out of bounds for shard length {}",
                    self.n_tokens
                )));
            }
            let row_off = row * seq_len;
            let first = Self::read_token(bytes, self.dtype, start);
            if let Some(vs) = vocab_size {
                if first < 0 || first >= vs {
                    return Err(IoError::Validation(format!(
                        "token id {first} out of range [0, {vs}) for vocab_size {vs}"
                    )));
                }
            }
            inputs[row_off] = first;
            for t in 1..seq_len {
                let tok = Self::read_token(bytes, self.dtype, start + t);
                if let Some(vs) = vocab_size {
                    if tok < 0 || tok >= vs {
                        return Err(IoError::Validation(format!(
                            "token id {tok} out of range [0, {vs}) for vocab_size {vs}"
                        )));
                    }
                }
                inputs[row_off + t] = tok;
                targets[row_off + t - 1] = tok;
            }
            let last = Self::read_token(bytes, self.dtype, start + seq_len);
            if let Some(vs) = vocab_size {
                if last < 0 || last >= vs {
                    return Err(IoError::Validation(format!(
                        "token id {last} out of range [0, {vs}) for vocab_size {vs}"
                    )));
                }
            }
            targets[row_off + seq_len - 1] = last;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;
    use object_store::PutPayload;

    #[tokio::test]
    async fn parallel_range_get_verifies_sha256_and_renames_atomically() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let data: Vec<u8> = (0..10_000u32)
            .flat_map(|v| (v as u16).to_le_bytes())
            .collect();
        let expected_sha = hex::encode(Sha256::digest(&data));
        let obj = ObjectPath::from("shards/part-00000.bin");
        store
            .put(&obj, PutPayload::from_bytes(Bytes::from(data.clone())))
            .await
            .unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let dst = tmp.path().join("part-00000.bin");
        let (size, sha) = download_shard_from_store(
            Arc::clone(&store),
            &obj,
            &dst,
            Some(data.len() as u64),
            Some(&expected_sha),
            1024, // force multiple parallel range GETs
            4,
            1,
            0,
        )
        .await
        .unwrap();

        assert_eq!(size, data.len() as u64);
        assert_eq!(sha, expected_sha);
        assert_eq!(std::fs::read(&dst).unwrap(), data);

        // No leftover .tmp-* files in cache directory
        let leftovers: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with(".tmp-"))
            .collect();
        assert!(leftovers.is_empty());
    }

    #[tokio::test]
    async fn corrupt_sha256_fails_and_cleans_tmp() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let data = vec![42u8; 4096];
        let obj = ObjectPath::from("shards/corrupt.bin");
        store
            .put(&obj, PutPayload::from_bytes(Bytes::from(data.clone())))
            .await
            .unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let dst = tmp.path().join("corrupt.bin");
        let err = download_shard_from_store(
            store,
            &obj,
            &dst,
            Some(data.len() as u64),
            Some("0000000000000000000000000000000000000000000000000000000000000000"),
            512,
            2,
            0,
            0,
        )
        .await
        .expect_err("expected SHA-256 mismatch error");
        assert!(err.to_string().contains("SHA-256 mismatch"));
        assert!(!dst.exists());
        let leftovers: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert!(leftovers.is_empty());
    }

    #[test]
    fn mmap_shard_reads_batches_and_checks_vocab_size() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("part-00000.bin");
        let tokens: Vec<u16> = (0..18).collect();
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap();

        let shard = MmapShard::open(&path, ShardDtype::Uint16, tokens.len()).unwrap();
        // stride = 9 (seq_len = 8), 2 chunks: [0..9] and [9..18]
        let mut inputs = vec![0i64; 2 * 8];
        let mut targets = vec![0i64; 2 * 8];
        shard
            .fill_batch_into(&[1, 0], 9, Some(100), &mut inputs, &mut targets)
            .unwrap();

        assert_eq!(&inputs[0..8], &[9, 10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(&targets[0..8], &[10, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(&inputs[8..16], &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(&targets[8..16], &[1, 2, 3, 4, 5, 6, 7, 8]);

        let err = shard
            .fill_batch_into(&[1], 9, Some(15), &mut [0; 8], &mut [0; 8])
            .expect_err("expected vocab_size violation");
        assert!(err.to_string().contains("vocab_size"));
    }

    #[test]
    fn mmap_shard_edge_cases_empty_truncated_bounds_and_negative_tokens() {
        let tmp = tempfile::tempdir().unwrap();

        // 1. Empty 0-byte file with n_tokens == 0 returns Validation error (not OS EINVAL)
        let empty = tmp.path().join("empty.bin");
        std::fs::write(&empty, []).unwrap();
        let err = MmapShard::open(&empty, ShardDtype::Uint16, 0)
            .err()
            .expect("expected validation error for n_tokens=0");
        assert!(matches!(err, IoError::Validation(_)));

        // 2. Truncated file returns Validation error
        let trunc = tmp.path().join("trunc.bin");
        std::fs::write(&trunc, [0u8; 4]).unwrap();
        let err = MmapShard::open(&trunc, ShardDtype::Uint16, 10)
            .err()
            .expect("expected validation error for truncated file");
        assert!(err.to_string().contains("too short"));

        // 3. Out-of-bounds chunk index & negative signed token rejected
        let signed = tmp.path().join("signed.bin");
        let toks: Vec<i32> = vec![1, 2, -5, 4, 5, 6];
        let raw: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
        std::fs::write(&signed, raw).unwrap();
        let shard = MmapShard::open(&signed, ShardDtype::Int32, toks.len()).unwrap();

        let err = shard
            .fill_batch_into(&[2], 4, None, &mut [0; 3], &mut [0; 3])
            .expect_err("expected out-of-bounds chunk error");
        assert!(err.to_string().contains("out of bounds"));

        let err = shard
            .fill_batch_into(&[0], 4, Some(100), &mut [0; 3], &mut [0; 3])
            .expect_err("expected negative token id rejection");
        assert!(err.to_string().contains("out of range"));
    }
}

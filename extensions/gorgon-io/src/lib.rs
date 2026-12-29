pub use gorgon_io_core::{r2, shard};

use std::path::PathBuf;
use std::sync::OnceLock;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use object_store::path::Path as ObjectPath;
use pyo3::exceptions::{PyFileNotFoundError, PyIOError, PyNotADirectoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use tokio::runtime::{Builder, Runtime};

use crate::r2::{
    build_s3_store, download_dir_from_store, parse_s3_uri, upload_dir_to_store, IoError, R2Config,
    UploadOptions, DEFAULT_CONCURRENCY, DEFAULT_MAX_RETRIES, DEFAULT_MULTIPART_CHUNK_BYTES,
    DEFAULT_MULTIPART_THRESHOLD_BYTES,
};
use crate::shard::{
    download_shard_from_store, read_object_bytes_from_store, MmapShard, ShardDtype,
    DEFAULT_RANGE_CHUNK_BYTES, DEFAULT_RANGE_CONCURRENCY,
};

static RUNTIME: OnceLock<Runtime> = OnceLock::new();

fn runtime() -> PyResult<&'static Runtime> {
    if let Some(rt) = RUNTIME.get() {
        return Ok(rt);
    }
    let rt = Builder::new_multi_thread()
        .enable_all()
        .thread_name("gorgon-io-tokio")
        .build()
        .map_err(|e| PyIOError::new_err(format!("failed to initialize tokio runtime: {e}")))?;
    Ok(RUNTIME.get_or_init(|| rt))
}

fn map_io_err(err: IoError) -> PyErr {
    match err {
        IoError::NotADirectory(msg) => PyNotADirectoryError::new_err(msg),
        IoError::InvalidUri(uri, msg) => {
            PyValueError::new_err(format!("invalid URI '{uri}': {msg}"))
        }
        IoError::Validation(msg) => PyValueError::new_err(msg),
        IoError::ObjectStore(object_store::Error::NotFound { path, .. }) => {
            PyFileNotFoundError::new_err(format!("remote object not found: {path}"))
        }
        IoError::ObjectStore(e) => PyIOError::new_err(e.to_string()),
        IoError::Io(e) => PyIOError::new_err(e.to_string()),
    }
}

/// Mirror a local directory tree to an `s3://` URI with concurrent multipart payloads
/// and strict `#440` sequential pointer-last ordering (`LATEST` always last).
#[pyfunction]
#[pyo3(signature = (
    local_dir,
    dst_uri,
    *,
    concurrency = DEFAULT_CONCURRENCY,
    multipart_threshold_bytes = DEFAULT_MULTIPART_THRESHOLD_BYTES,
    multipart_chunk_bytes = DEFAULT_MULTIPART_CHUNK_BYTES,
    max_retries = DEFAULT_MAX_RETRIES,
    active_slot_only = false,
    endpoint_url = None
))]
#[allow(clippy::too_many_arguments)]
fn upload_dir(
    py: Python<'_>,
    local_dir: String,
    dst_uri: String,
    concurrency: usize,
    multipart_threshold_bytes: usize,
    multipart_chunk_bytes: usize,
    max_retries: usize,
    active_slot_only: bool,
    endpoint_url: Option<String>,
) -> PyResult<Vec<String>> {
    let rt = runtime()?;
    let cfg = R2Config::from_env(endpoint_url);
    let (bucket, prefix) = parse_s3_uri(&dst_uri).map_err(map_io_err)?;
    let store = build_s3_store(&bucket, &cfg).map_err(map_io_err)?;
    let local_path = PathBuf::from(local_dir);
    let opts = UploadOptions {
        concurrency,
        multipart_threshold_bytes,
        multipart_chunk_bytes,
        max_retries,
        active_slot_only,
        ..UploadOptions::default()
    };

    py.allow_threads(|| {
        rt.block_on(upload_dir_to_store(
            store,
            &bucket,
            &prefix,
            &local_path,
            opts,
        ))
    })
    .map_err(map_io_err)
}

/// Pull every object under an `s3://` prefix to a local directory concurrently via atomic rename.
#[pyfunction]
#[pyo3(signature = (
    src_uri,
    local_dir,
    *,
    concurrency = DEFAULT_CONCURRENCY,
    max_retries = DEFAULT_MAX_RETRIES,
    endpoint_url = None
))]
fn download_dir(
    py: Python<'_>,
    src_uri: String,
    local_dir: String,
    concurrency: usize,
    max_retries: usize,
    endpoint_url: Option<String>,
) -> PyResult<Vec<String>> {
    let rt = runtime()?;
    let cfg = R2Config::from_env(endpoint_url);
    let (bucket, prefix) = parse_s3_uri(&src_uri).map_err(map_io_err)?;
    let store = build_s3_store(&bucket, &cfg).map_err(map_io_err)?;
    let local_path = PathBuf::from(local_dir);

    py.allow_threads(|| {
        rt.block_on(download_dir_from_store(
            store,
            &prefix,
            &local_path,
            concurrency,
            max_retries,
            100,
        ))
    })
    .map_err(map_io_err)
}

/// Download a single shard object via parallel HTTP range GETs with single-pass SHA-256
/// verification and atomic rename into `dst_path`. Returns `(size_bytes, sha256_hex)`.
#[pyfunction]
#[pyo3(signature = (
    src_uri,
    dst_path,
    *,
    expected_size = None,
    expected_sha256 = None,
    range_chunk_bytes = DEFAULT_RANGE_CHUNK_BYTES,
    concurrency = DEFAULT_RANGE_CONCURRENCY,
    max_retries = DEFAULT_MAX_RETRIES,
    endpoint_url = None
))]
#[allow(clippy::too_many_arguments)]
fn download_shard_verified(
    py: Python<'_>,
    src_uri: String,
    dst_path: String,
    expected_size: Option<u64>,
    expected_sha256: Option<String>,
    range_chunk_bytes: usize,
    concurrency: usize,
    max_retries: usize,
    endpoint_url: Option<String>,
) -> PyResult<(u64, String)> {
    let rt = runtime()?;
    let cfg = R2Config::from_env(endpoint_url);
    let (bucket, prefix) = parse_s3_uri(&src_uri).map_err(map_io_err)?;
    let obj_path = ObjectPath::parse(&prefix)
        .map_err(|e| PyValueError::new_err(format!("invalid object path '{prefix}': {e}")))?;
    let store = build_s3_store(&bucket, &cfg).map_err(map_io_err)?;
    let dst = PathBuf::from(dst_path);

    py.allow_threads(|| {
        rt.block_on(download_shard_from_store(
            store,
            &obj_path,
            &dst,
            expected_size,
            expected_sha256.as_deref(),
            range_chunk_bytes,
            concurrency,
            max_retries,
            100,
        ))
    })
    .map_err(map_io_err)
}

/// Fetch an object from `s3://` as raw bytes (e.g. `manifest.json`).
#[pyfunction]
#[pyo3(signature = (src_uri, *, max_retries = DEFAULT_MAX_RETRIES, endpoint_url = None))]
fn read_object_bytes<'py>(
    py: Python<'py>,
    src_uri: String,
    max_retries: usize,
    endpoint_url: Option<String>,
) -> PyResult<Bound<'py, PyBytes>> {
    let rt = runtime()?;
    let cfg = R2Config::from_env(endpoint_url);
    let (bucket, prefix) = parse_s3_uri(&src_uri).map_err(map_io_err)?;
    let obj_path = ObjectPath::parse(&prefix)
        .map_err(|e| PyValueError::new_err(format!("invalid object path '{prefix}': {e}")))?;
    let store = build_s3_store(&bucket, &cfg).map_err(map_io_err)?;

    let bytes = py
        .allow_threads(|| {
            rt.block_on(read_object_bytes_from_store(
                store,
                &obj_path,
                max_retries,
                100,
            ))
        })
        .map_err(map_io_err)?;
    Ok(PyBytes::new(py, &bytes))
}

type BatchArrays<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<i64>>);

/// Memory-mapped local shard reader producing zero-copy `(inputs, targets)` NumPy `int64` batches.
#[pyclass]
pub struct MmapShardReader {
    inner: MmapShard,
}

#[pymethods]
impl MmapShardReader {
    #[new]
    fn new(path: String, dtype: &str, n_tokens: usize) -> PyResult<Self> {
        let parsed = ShardDtype::parse(dtype).map_err(map_io_err)?;
        let inner = MmapShard::open(&PathBuf::from(path), parsed, n_tokens).map_err(map_io_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (chunk_indices, stride, vocab_size = None))]
    fn read_batch<'py>(
        &self,
        py: Python<'py>,
        chunk_indices: Vec<usize>,
        stride: usize,
        vocab_size: Option<i64>,
    ) -> PyResult<BatchArrays<'py>> {
        if stride < 2 {
            return Err(PyValueError::new_err(format!(
                "stride must be >= 2, got {stride}"
            )));
        }
        let batch_size = chunk_indices.len();
        let seq_len = stride - 1;
        let total_elems = batch_size.checked_mul(seq_len).ok_or_else(|| {
            PyValueError::new_err(format!(
                "batch size overflow: batch_size={batch_size} * seq_len={seq_len}"
            ))
        })?;

        let (inputs, targets) = py
            .allow_threads(|| {
                let mut inputs = vec![0i64; total_elems];
                let mut targets = vec![0i64; total_elems];
                self.inner
                    .fill_batch_into(
                        &chunk_indices,
                        stride,
                        vocab_size,
                        &mut inputs,
                        &mut targets,
                    )
                    .map(|()| (inputs, targets))
            })
            .map_err(map_io_err)?;

        let inp_arr = Array2::from_shape_vec((batch_size, seq_len), inputs)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let tgt_arr = Array2::from_shape_vec((batch_size, seq_len), targets)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        Ok((inp_arr.into_pyarray(py), tgt_arr.into_pyarray(py)))
    }

    fn close(&mut self) {
        self.inner.close();
    }
}

#[pymodule]
fn gorgon_io(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(upload_dir, m)?)?;
    m.add_function(wrap_pyfunction!(download_dir, m)?)?;
    m.add_function(wrap_pyfunction!(download_shard_verified, m)?)?;
    m.add_function(wrap_pyfunction!(read_object_bytes, m)?)?;
    m.add_class::<MmapShardReader>()?;
    Ok(())
}

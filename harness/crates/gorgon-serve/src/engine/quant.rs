//! Safe quantization primitives: W4A16/W8A16 group-affine linear layers matching
//! `src/eval/quantize.py::mlx_affine_quantize`, and per-row symmetric INT8 Engram
//! tables (`1.0 KB/token` compact storage, zero `unsafe`).

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use half::{bf16, f16};
use rayon::prelude::*;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;

use crate::engine::config::QuantConfig;
use crate::error::{Result, ServeError};

/// Compute / storage precision for linear layer weights in `gorgon-serve`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightPrecision {
    #[default]
    F32,
    F16,
    BF16,
}

impl WeightPrecision {
    /// Convert to the corresponding Candle `DType`.
    pub fn to_candle_dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::F16 => DType::F16,
            Self::BF16 => DType::BF16,
        }
    }

    /// Select the fastest safe default precision for `device` (`f16` on Metal, `bf16` on CUDA, `f32` on CPU).
    pub fn default_for_device(device: &Device) -> Self {
        match device {
            Device::Metal(_) => Self::F16,
            Device::Cuda(_) => Self::BF16,
            Device::Cpu => Self::F32,
        }
    }
}

/// Safely extract a `safetensors::TensorView` into a Candle `f32` `Tensor` on `device`.
pub fn view_to_f32_tensor(name: &str, view: &TensorView<'_>, device: &Device) -> Result<Tensor> {
    let shape: Vec<usize> = view.shape().to_vec();
    let data = view.data();
    let vals: Vec<f32> = match view.dtype() {
        StDtype::F32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        StDtype::F16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c).to_f32())
            .collect(),
        StDtype::BF16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect(),
        other => {
            return Err(ServeError::InvalidWeight {
                name: name.to_string(),
                detail: format!("expected floating-point dtype, got {other:?}"),
            });
        }
    };
    Ok(Tensor::from_vec(vals, shape.as_slice(), device)?)
}

/// Safely extract a `u32` `TensorView` into `Vec<u32>`.
pub fn view_to_u32_vec(name: &str, view: &TensorView<'_>) -> Result<(Vec<u32>, Vec<usize>)> {
    if view.dtype() != StDtype::U32 {
        return Err(ServeError::InvalidWeight {
            name: name.to_string(),
            detail: format!("expected U32 dtype, got {:?}", view.dtype()),
        });
    }
    let vals: Vec<u32> = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    Ok((vals, view.shape().to_vec()))
}

/// Safely extract an `i8` `TensorView` into `Vec<i8>`.
pub fn view_to_i8_vec(name: &str, view: &TensorView<'_>) -> Result<(Vec<i8>, Vec<usize>)> {
    if view.dtype() != StDtype::I8 {
        return Err(ServeError::InvalidWeight {
            name: name.to_string(),
            detail: format!("expected I8 dtype, got {:?}", view.dtype()),
        });
    }
    let vals: Vec<i8> = view.data().iter().map(|&b| b as i8).collect();
    Ok((vals, view.shape().to_vec()))
}

/// Safely extract a float `TensorView` into `Vec<f32>`.
pub fn view_to_f32_vec(name: &str, view: &TensorView<'_>) -> Result<(Vec<f32>, Vec<usize>)> {
    let data = view.data();
    let vals: Vec<f32> = match view.dtype() {
        StDtype::F32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        StDtype::F16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c).to_f32())
            .collect(),
        StDtype::BF16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect(),
        other => {
            return Err(ServeError::InvalidWeight {
                name: name.to_string(),
                detail: format!("expected floating-point dtype, got {other:?}"),
            });
        }
    };
    Ok((vals, view.shape().to_vec()))
}

/// Unpack little-endian `u32` packed codes and dequantize via group-wise affine
/// parameters (`codes * scales + biases`), matching `src/eval/quantize.py::mlx_affine_dequantize`.
pub fn dequantize_mlx_affine(
    packed: &[u32],
    scales: &[f32],
    biases: &[f32],
    rows: usize,
    cols: usize,
    bits: u8,
    group_size: usize,
) -> Result<Vec<f32>> {
    if !matches!(bits, 2 | 4 | 8) {
        return Err(ServeError::Config(format!(
            "unsupported affine quant bit width {bits} (expected 2, 4, or 8)"
        )));
    }
    if group_size == 0 || !cols.is_multiple_of(group_size) {
        return Err(ServeError::Config(format!(
            "group_size={group_size} must evenly divide cols={cols}"
        )));
    }
    let per_word = 32usize / (bits as usize);
    if !cols.is_multiple_of(per_word) {
        return Err(ServeError::Config(format!(
            "cols={cols} must be a multiple of 32/bits={per_word}"
        )));
    }
    let n_words = cols / per_word;
    let n_groups = cols / group_size;
    if packed.len() != rows * n_words {
        return Err(ServeError::InvalidWeight {
            name: "packed".to_string(),
            detail: format!(
                "packed length {} != rows({rows}) * n_words({n_words})",
                packed.len()
            ),
        });
    }
    if scales.len() != rows * n_groups || biases.len() != rows * n_groups {
        return Err(ServeError::InvalidWeight {
            name: "scales/biases".to_string(),
            detail: format!(
                "scales({})/biases({}) != rows({rows}) * n_groups({n_groups})",
                scales.len(),
                biases.len()
            ),
        });
    }

    if rows == 0 || cols == 0 {
        return Ok(Vec::new());
    }
    let mask: u32 = (1u32 << bits) - 1;
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(cols).enumerate().for_each(|(r, o_row)| {
        let p_row = &packed[r * n_words..(r + 1) * n_words];
        let s_row = &scales[r * n_groups..(r + 1) * n_groups];
        let b_row = &biases[r * n_groups..(r + 1) * n_groups];
        for (c, slot) in o_row.iter_mut().enumerate() {
            let word = p_row[c / per_word];
            let shift = (c % per_word) * (bits as usize);
            let code = ((word >> shift) & mask) as f64;
            let g = c / group_size;
            let val = code * (s_row[g] as f64) + (b_row[g] as f64);
            *slot = val as f32;
        }
    });
    Ok(out)
}

/// Pack unpacked `u32` codes `(rows, cols)` into little-endian `u32` words.
pub fn pack_uint32_codes(codes: &[u32], rows: usize, cols: usize, bits: u8) -> Result<Vec<u32>> {
    if !matches!(bits, 2 | 4 | 8) {
        return Err(ServeError::Config(format!("unsupported bits={bits}")));
    }
    let per_word = 32usize / (bits as usize);
    if !cols.is_multiple_of(per_word) || codes.len() != rows * cols {
        return Err(ServeError::Config(
            "invalid shape for pack_uint32_codes".to_string(),
        ));
    }
    let n_words = cols / per_word;
    let mut packed = vec![0u32; rows * n_words];
    for r in 0..rows {
        for c in 0..cols {
            let w_idx = r * n_words + (c / per_word);
            let shift = (c % per_word) * (bits as usize);
            packed[w_idx] |= codes[r * cols + c] << shift;
        }
    }
    Ok(packed)
}

/// Quantize a 2D `f32` matrix `(rows, cols)` using `mlx_affine_quantize` (signed scale,
/// zero-preserving edge-exact). Returns `(packed_u32, scales, biases)`.
pub fn mlx_affine_quantize(
    w: &[f32],
    rows: usize,
    cols: usize,
    bits: u8,
    group_size: usize,
) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>)> {
    if !matches!(bits, 2 | 4 | 8) || group_size == 0 || !cols.is_multiple_of(group_size) {
        return Err(ServeError::Config(
            "invalid bits or group_size for mlx_affine_quantize".to_string(),
        ));
    }
    if w.len() != rows * cols {
        return Err(ServeError::Config(
            "weight length mismatch in mlx_affine_quantize".to_string(),
        ));
    }
    let n_groups = cols / group_size;
    let n = ((1u32 << bits) - 1) as f64;
    let mut codes = vec![0u32; rows * cols];
    let mut scales = vec![0.0f32; rows * n_groups];
    let mut biases = vec![0.0f32; rows * n_groups];

    for r in 0..rows {
        for g in 0..n_groups {
            let base = r * cols + g * group_size;
            let slice = &w[base..base + group_size];
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            for &v in slice {
                let vf = v as f64;
                if vf < mn {
                    mn = vf;
                }
                if vf > mx {
                    mx = vf;
                }
            }
            let mask = mn.abs() > mx.abs();
            let mut s0 = (mx - mn).max(1e-7) / n;
            if !mask {
                s0 = -s0;
            }
            let edge = if mask { mn } else { mx };
            let q0 = (edge / s0).round();
            let (scale, bias) = if q0 == 0.0 {
                (s0, 0.0)
            } else {
                (edge / q0, edge)
            };
            scales[r * n_groups + g] = scale as f32;
            biases[r * n_groups + g] = bias as f32;
            for i in 0..group_size {
                let q = (((slice[i] as f64) - bias) / scale).round().clamp(0.0, n) as u32;
                codes[base + i] = q;
            }
        }
    }
    let packed = pack_uint32_codes(&codes, rows, cols, bits)?;
    Ok((packed, scales, biases))
}

/// Linear layer supporting both full-precision/low-precision pre-transposed dense weights
/// and compact group-affine quantized weights (`W4A16` / `W8A16` / `W2A16`).
#[derive(Debug, Clone)]
pub enum LinearLayer {
    Dense {
        /// Pre-transposed contiguous weight matrix `(in_features, out_features)` in `weight_dtype`.
        weight_t: Tensor,
        out_features: usize,
        weight_dtype: DType,
        bias: Option<Tensor>,
    },
    AffineQuant {
        packed: Vec<u32>,
        scales: Vec<f32>,
        biases: Vec<f32>,
        out_features: usize,
        in_features: usize,
        bits: u8,
        group_size: usize,
        weight_dtype: DType,
        bias: Option<Tensor>,
        device: Device,
    },
}

impl LinearLayer {
    /// Construct a dense linear layer from `weight` `(out_features, in_features)` and optional `bias`.
    pub fn dense(weight: Tensor, bias: Option<Tensor>) -> Self {
        let out_features = weight.dim(0).unwrap_or(0);
        let weight_dtype = weight.dtype();
        let weight_t = weight
            .t()
            .and_then(|t| t.contiguous())
            .expect("LinearLayer::dense weight transpose failed");
        Self::Dense {
            weight_t,
            out_features,
            weight_dtype,
            bias,
        }
    }

    /// Construct a dense linear layer cast to `precision` and pre-transposed on `weight.device()`.
    pub fn dense_with_precision(
        weight: Tensor,
        bias: Option<Tensor>,
        precision: WeightPrecision,
    ) -> Result<Self> {
        let target_dtype = precision.to_candle_dtype();
        let out_features = weight.dim(0)?;
        let w_cast = if weight.dtype() == target_dtype {
            weight
        } else {
            weight.to_dtype(target_dtype)?
        };
        let weight_t = w_cast.t()?.contiguous()?;
        Ok(Self::Dense {
            weight_t,
            out_features,
            weight_dtype: target_dtype,
            bias,
        })
    }

    /// Construct a compact affine-quantized linear layer (default `F32` compute dtype).
    #[allow(clippy::too_many_arguments)]
    pub fn affine_quant(
        packed: Vec<u32>,
        scales: Vec<f32>,
        biases: Vec<f32>,
        out_features: usize,
        in_features: usize,
        bits: u8,
        group_size: usize,
        bias: Option<Tensor>,
        device: Device,
    ) -> Result<Self> {
        Self::affine_quant_with_precision(
            packed,
            scales,
            biases,
            out_features,
            in_features,
            bits,
            group_size,
            bias,
            device,
            WeightPrecision::F32,
        )
    }

    /// Construct a compact affine-quantized linear layer with an explicit compute `WeightPrecision`.
    #[allow(clippy::too_many_arguments)]
    pub fn affine_quant_with_precision(
        packed: Vec<u32>,
        scales: Vec<f32>,
        biases: Vec<f32>,
        out_features: usize,
        in_features: usize,
        bits: u8,
        group_size: usize,
        bias: Option<Tensor>,
        device: Device,
        precision: WeightPrecision,
    ) -> Result<Self> {
        // Validate quant parameters and dimensions eagerly on load.
        if !matches!(bits, 2 | 4 | 8) {
            return Err(ServeError::Config(format!(
                "unsupported affine quant bit width {bits} (expected 2, 4, or 8)"
            )));
        }
        if group_size == 0 || !in_features.is_multiple_of(group_size) {
            return Err(ServeError::Config(format!(
                "group_size={group_size} must be > 0 and evenly divide in_features={in_features}"
            )));
        }
        let per_word = 32usize / (bits as usize);
        if !in_features.is_multiple_of(per_word) {
            return Err(ServeError::Config(format!(
                "in_features={in_features} must be a multiple of 32/bits={per_word}"
            )));
        }
        let n_words = in_features / per_word;
        let n_groups = in_features / group_size;
        if packed.len() != out_features * n_words
            || scales.len() != out_features * n_groups
            || biases.len() != out_features * n_groups
        {
            return Err(ServeError::Config(format!(
                "invalid AffineQuant dimensions for ({out_features}, {in_features}) bits={bits} gs={group_size}"
            )));
        }
        Ok(Self::AffineQuant {
            packed,
            scales,
            biases,
            out_features,
            in_features,
            bits,
            group_size,
            weight_dtype: precision.to_candle_dtype(),
            bias,
            device,
        })
    }

    /// Compute `x @ W^T + bias` for arbitrary leading dimensions `(..., in_features)`, returning `F32`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dims = x.dims().to_vec();
        let last_dim = *orig_dims
            .last()
            .ok_or_else(|| ServeError::State("LinearLayer::forward received scalar".to_string()))?;
        let batch_rows: usize = orig_dims[..orig_dims.len() - 1].iter().product();
        let x2d = x.reshape((batch_rows, last_dim))?;

        let (y2d_raw, out_features, bias_opt) = match self {
            Self::Dense {
                weight_t,
                out_features,
                weight_dtype,
                bias,
            } => {
                // Candle's CPU backend does not implement native BF16 matmul; promote to F32 on CPU
                // while keeping compact BF16 storage in RAM.
                let compute_dtype =
                    if matches!(weight_t.device(), Device::Cpu) && *weight_dtype == DType::BF16 {
                        DType::F32
                    } else {
                        *weight_dtype
                    };
                let x_in = if x2d.dtype() == compute_dtype {
                    x2d.contiguous()?
                } else {
                    x2d.to_dtype(compute_dtype)?.contiguous()?
                };
                let y = if compute_dtype == *weight_dtype {
                    x_in.matmul(weight_t)?
                } else {
                    x_in.matmul(&weight_t.to_dtype(compute_dtype)?)?
                };
                (y, *out_features, bias.as_ref())
            }
            Self::AffineQuant {
                packed,
                scales,
                biases,
                out_features,
                in_features,
                bits,
                group_size,
                weight_dtype,
                bias,
                device,
            } => {
                let deq = dequantize_mlx_affine(
                    packed,
                    scales,
                    biases,
                    *out_features,
                    *in_features,
                    *bits,
                    *group_size,
                )?;
                let w = Tensor::from_vec(deq, (*out_features, *in_features), device)?;
                let compute_dtype = if matches!(device, Device::Cpu) && *weight_dtype == DType::BF16
                {
                    DType::F32
                } else {
                    *weight_dtype
                };
                let w_cast = if compute_dtype == DType::F32 {
                    w
                } else {
                    w.to_dtype(compute_dtype)?
                };
                let x_in = if x2d.dtype() == compute_dtype {
                    x2d.contiguous()?
                } else {
                    x2d.to_dtype(compute_dtype)?.contiguous()?
                };
                let y = x_in.matmul(&w_cast.t()?.contiguous()?)?;
                (y, *out_features, bias.as_ref())
            }
        };

        let y2d = if y2d_raw.dtype() == DType::F32 {
            y2d_raw
        } else {
            y2d_raw.to_dtype(DType::F32)?
        };
        let y2d = if let Some(b) = bias_opt {
            y2d.broadcast_add(b)?
        } else {
            y2d
        };
        let mut out_dims = orig_dims;
        *out_dims.last_mut().expect("non-empty dims") = out_features;
        Ok(y2d.reshape(out_dims.as_slice())?)
    }

    /// Materialize the full fp32 weight matrix `(out_features, in_features)` (e.g. for tied `lm_head`).
    pub fn to_dense_weight(&self) -> Result<Tensor> {
        match self {
            Self::Dense { weight_t, .. } => Ok(weight_t.t()?.contiguous()?.to_dtype(DType::F32)?),
            Self::AffineQuant {
                packed,
                scales,
                biases,
                out_features,
                in_features,
                bits,
                group_size,
                device,
                ..
            } => {
                let deq = dequantize_mlx_affine(
                    packed,
                    scales,
                    biases,
                    *out_features,
                    *in_features,
                    *bits,
                    *group_size,
                )?;
                Ok(Tensor::from_vec(
                    deq,
                    (*out_features, *in_features),
                    device,
                )?)
            }
        }
    }
}

/// Safe compact Engram embedding table: either per-row symmetric INT8 (`Vec<i8>` + `Vec<f32>`
/// per-row scales, zero `unsafe`) or full `f32` table.
#[derive(Debug, Clone)]
pub enum EngramTable {
    Int8 {
        weights: Vec<i8>,
        scales: Vec<f32>,
        num_rows: usize,
        head_dim: usize,
    },
    Fp32 {
        weights: Vec<f32>,
        num_rows: usize,
        head_dim: usize,
    },
}

impl EngramTable {
    /// Quantize an fp32 `(num_rows, head_dim)` table to per-row symmetric INT8.
    pub fn quantize_rowwise_int8(w: &[f32], num_rows: usize, head_dim: usize) -> Result<Self> {
        if w.len() != num_rows * head_dim {
            return Err(ServeError::Config(
                "engram table weight length mismatch".to_string(),
            ));
        }
        let mut weights = vec![0i8; num_rows * head_dim];
        let mut scales = vec![0.0f32; num_rows];
        for r in 0..num_rows {
            let row = &w[r * head_dim..(r + 1) * head_dim];
            let absmax = row.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale = if absmax == 0.0 { 1.0 } else { absmax / 127.0 };
            scales[r] = scale;
            for d in 0..head_dim {
                let q = (row[d] / scale).round().clamp(-127.0, 127.0) as i8;
                weights[r * head_dim + d] = q;
            }
        }
        Ok(Self::Int8 {
            weights,
            scales,
            num_rows,
            head_dim,
        })
    }

    pub fn is_int8(&self) -> bool {
        matches!(self, Self::Int8 { .. })
    }

    pub fn head_dim(&self) -> usize {
        match self {
            Self::Int8 { head_dim, .. } | Self::Fp32 { head_dim, .. } => *head_dim,
        }
    }

    pub fn storage_bytes(&self) -> usize {
        match self {
            Self::Int8 {
                weights, scales, ..
            } => weights.len() + scales.len() * std::mem::size_of::<f32>(),
            Self::Fp32 { weights, .. } => weights.len() * std::mem::size_of::<f32>(),
        }
    }

    /// Gather and dequantize strictly the requested row indices into an fp32 `Vec<f32>`
    /// of length `indices.len() * head_dim`.
    pub fn gather_rows_f32(&self, indices: &[usize]) -> Result<Vec<f32>> {
        match self {
            Self::Int8 {
                weights,
                scales,
                num_rows,
                head_dim,
            } => {
                let mut out = vec![0.0f32; indices.len() * head_dim];
                for (i, &row) in indices.iter().enumerate() {
                    if row >= *num_rows {
                        return Err(ServeError::State(format!(
                            "engram row index {row} out of range 0..{num_rows}"
                        )));
                    }
                    let s = scales[row];
                    let src = &weights[row * head_dim..(row + 1) * head_dim];
                    let dst = &mut out[i * head_dim..(i + 1) * head_dim];
                    for d in 0..*head_dim {
                        dst[d] = (src[d] as f32) * s;
                    }
                }
                Ok(out)
            }
            Self::Fp32 {
                weights,
                num_rows,
                head_dim,
            } => {
                let mut out = vec![0.0f32; indices.len() * head_dim];
                for (i, &row) in indices.iter().enumerate() {
                    if row >= *num_rows {
                        return Err(ServeError::State(format!(
                            "engram row index {row} out of range 0..{num_rows}"
                        )));
                    }
                    let src = &weights[row * head_dim..(row + 1) * head_dim];
                    let dst = &mut out[i * head_dim..(i + 1) * head_dim];
                    dst.copy_from_slice(src);
                }
                Ok(out)
            }
        }
    }
}

/// Safe in-memory wrapper over a `.safetensors` file (read via `std::fs::read`, zero `unsafe` mmap).
pub struct WeightStore {
    bytes: Vec<u8>,
    quant: Option<QuantConfig>,
    device: Device,
    precision: WeightPrecision,
    materialize_quant: bool,
}

impl WeightStore {
    pub fn from_file(path: &Path, quant: Option<QuantConfig>, device: Device) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        // Validate safetensors header eagerly.
        let _ = SafeTensors::deserialize(&bytes)?;
        Ok(Self {
            bytes,
            quant,
            device,
            precision: WeightPrecision::F32,
            materialize_quant: false,
        })
    }

    pub fn from_bytes(bytes: Vec<u8>, quant: Option<QuantConfig>, device: Device) -> Result<Self> {
        let _ = SafeTensors::deserialize(&bytes)?;
        Ok(Self {
            bytes,
            quant,
            device,
            precision: WeightPrecision::F32,
            materialize_quant: false,
        })
    }

    /// Configure linear weight precision and on-load quantized weight materialization.
    pub fn with_options(mut self, precision: WeightPrecision, materialize_quant: bool) -> Self {
        self.precision = precision;
        self.materialize_quant = materialize_quant;
        self
    }

    pub fn precision(&self) -> WeightPrecision {
        self.precision
    }

    pub fn materialize_quant(&self) -> bool {
        self.materialize_quant
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    fn tensors(&self) -> Result<SafeTensors<'_>> {
        Ok(SafeTensors::deserialize(&self.bytes)?)
    }

    pub fn contains(&self, key: &str) -> Result<bool> {
        let st = self.tensors()?;
        Ok(st.tensor(key).is_ok())
    }

    pub fn get_f32(&self, key: &str) -> Result<Tensor> {
        let st = self.tensors()?;
        let view = st
            .tensor(key)
            .map_err(|_| ServeError::MissingWeight(key.to_string()))?;
        view_to_f32_tensor(key, &view, &self.device)
    }

    /// Load a linear layer at `module_path` (e.g. `"layers.0.mixer.in_proj"`), automatically
    /// handling W4/W8/W2 affine-quantized weights when present in `quant.targets` or when
    /// `{module_path}.scales` + `{module_path}.biases` exist alongside `U32` `{module_path}.weight`.
    pub fn get_linear(&self, module_path: &str, has_bias: bool) -> Result<LinearLayer> {
        let st = self.tensors()?;
        let w_key = format!("{module_path}.weight");
        let b_key = format!("{module_path}.bias");
        let bias = if has_bias {
            Some(self.get_f32(&b_key)?)
        } else {
            None
        };

        let quant_bits = self
            .quant
            .as_ref()
            .and_then(|q| q.targets.get(module_path).copied());

        if let Some(bits) = quant_bits {
            let group_size = self.quant.as_ref().map(|q| q.group_size).unwrap_or(64);
            let s_key = format!("{module_path}.scales");
            let bi_key = format!("{module_path}.biases");
            let w_view = st
                .tensor(&w_key)
                .map_err(|_| ServeError::MissingWeight(w_key.clone()))?;
            let s_view = st
                .tensor(&s_key)
                .map_err(|_| ServeError::MissingWeight(s_key.clone()))?;
            let bi_view = st
                .tensor(&bi_key)
                .map_err(|_| ServeError::MissingWeight(bi_key.clone()))?;
            let (packed, w_shape) = view_to_u32_vec(&w_key, &w_view)?;
            let (scales, s_shape) = view_to_f32_vec(&s_key, &s_view)?;
            let (biases, _) = view_to_f32_vec(&bi_key, &bi_view)?;
            if w_shape.len() != 2 || s_shape.len() != 2 {
                return Err(ServeError::InvalidWeight {
                    name: w_key,
                    detail: "quantized linear weights/scales must be 2D".to_string(),
                });
            }
            let out_features = w_shape[0];
            let in_features = s_shape[1] * group_size;
            if self.materialize_quant {
                let deq = dequantize_mlx_affine(
                    &packed,
                    &scales,
                    &biases,
                    out_features,
                    in_features,
                    bits,
                    group_size,
                )?;
                let w = Tensor::from_vec(deq, (out_features, in_features), &self.device)?;
                return LinearLayer::dense_with_precision(w, bias, self.precision);
            }
            return LinearLayer::affine_quant_with_precision(
                packed,
                scales,
                biases,
                out_features,
                in_features,
                bits,
                group_size,
                bias,
                self.device.clone(),
                self.precision,
            );
        }

        let w = self.get_f32(&w_key)?;
        LinearLayer::dense_with_precision(w, bias, self.precision)
    }

    /// Load an embedding weight matrix `(vocab_size, d_model)` directly in `F32` without
    /// transposing or downcasting through `self.precision`.
    pub fn get_embedding_weight(&self, module_path: &str) -> Result<Tensor> {
        let st = self.tensors()?;
        let w_key = format!("{module_path}.weight");
        let quant_bits = self
            .quant
            .as_ref()
            .and_then(|q| q.targets.get(module_path).copied());
        if let Some(bits) = quant_bits {
            let group_size = self.quant.as_ref().map(|q| q.group_size).unwrap_or(64);
            let s_key = format!("{module_path}.scales");
            let bi_key = format!("{module_path}.biases");
            let w_view = st
                .tensor(&w_key)
                .map_err(|_| ServeError::MissingWeight(w_key.clone()))?;
            let s_view = st
                .tensor(&s_key)
                .map_err(|_| ServeError::MissingWeight(s_key.clone()))?;
            let bi_view = st
                .tensor(&bi_key)
                .map_err(|_| ServeError::MissingWeight(bi_key.clone()))?;
            let (packed, w_shape) = view_to_u32_vec(&w_key, &w_view)?;
            let (scales, s_shape) = view_to_f32_vec(&s_key, &s_view)?;
            let (biases, _) = view_to_f32_vec(&bi_key, &bi_view)?;
            if w_shape.len() != 2 || s_shape.len() != 2 {
                return Err(ServeError::InvalidWeight {
                    name: w_key,
                    detail: "quantized embedding weights/scales must be 2D".to_string(),
                });
            }
            let out_features = w_shape[0];
            let in_features = s_shape[1] * group_size;
            let deq = dequantize_mlx_affine(
                &packed,
                &scales,
                &biases,
                out_features,
                in_features,
                bits,
                group_size,
            )?;
            return Ok(Tensor::from_vec(
                deq,
                (out_features, in_features),
                &self.device,
            )?);
        }
        self.get_f32(&w_key)
    }

    /// Load an Engram table at `module_path` (e.g. `"engram_blocks.0.engram_tables.0"`),
    /// preserving compact per-row symmetric INT8 storage when `{module_path}.scales` exists.
    pub fn get_engram_table(&self, module_path: &str) -> Result<EngramTable> {
        let st = self.tensors()?;
        let w_key = format!("{module_path}.weight");
        let s_key = format!("{module_path}.scales");
        let w_view = st
            .tensor(&w_key)
            .map_err(|_| ServeError::MissingWeight(w_key.clone()))?;
        if let Ok(s_view) = st.tensor(&s_key) {
            let (weights, w_shape) = view_to_i8_vec(&w_key, &w_view)?;
            let (scales, s_shape) = view_to_f32_vec(&s_key, &s_view)?;
            if w_shape.len() != 2 || s_shape.len() != 1 || s_shape[0] != w_shape[0] {
                return Err(ServeError::InvalidWeight {
                    name: w_key,
                    detail: format!(
                        "invalid INT8 Engram shapes: weight={w_shape:?}, scales={s_shape:?}"
                    ),
                });
            }
            return Ok(EngramTable::Int8 {
                weights,
                scales,
                num_rows: w_shape[0],
                head_dim: w_shape[1],
            });
        }

        let (weights, w_shape) = view_to_f32_vec(&w_key, &w_view)?;
        if w_shape.len() != 2 {
            return Err(ServeError::InvalidWeight {
                name: w_key,
                detail: format!("expected 2D Engram table, got {w_shape:?}"),
            });
        }
        Ok(EngramTable::Fp32 {
            weights,
            num_rows: w_shape[0],
            head_dim: w_shape[1],
        })
    }

    /// Load any optional `moe_route_bias.{layer_idx}` tensors present in the checkpoint.
    pub fn get_route_biases(&self) -> Result<HashMap<usize, Vec<f32>>> {
        let st = self.tensors()?;
        let mut out = HashMap::new();
        for name in st.names() {
            if let Some(rest) = name.strip_prefix("moe_route_bias.") {
                if let Ok(idx) = rest.parse::<usize>() {
                    let view = st.tensor(name)?;
                    let (vals, _) = view_to_f32_vec(name, &view)?;
                    out.insert(idx, vals);
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlx_affine_w4_roundtrip_and_linear_forward() {
        let rows = 8;
        let cols = 64;
        let group_size = 32;
        let bits = 4;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.037).sin() * 0.5)
            .collect();

        let (packed, scales, biases) =
            mlx_affine_quantize(&w, rows, cols, bits, group_size).unwrap();
        let deq =
            dequantize_mlx_affine(&packed, &scales, &biases, rows, cols, bits, group_size).unwrap();

        let max_err = w
            .iter()
            .zip(deq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.08, "W4 max quant error too large: {max_err}");

        let dev = Device::Cpu;
        let q_lin = LinearLayer::affine_quant(
            packed,
            scales,
            biases,
            rows,
            cols,
            bits,
            group_size,
            None,
            dev.clone(),
        )
        .unwrap();
        let d_lin = LinearLayer::dense(Tensor::from_vec(deq, (rows, cols), &dev).unwrap(), None);

        let x_vec: Vec<f32> = (0..2 * 3 * cols)
            .map(|i| ((i as f32) * 0.11).cos())
            .collect();
        let x = Tensor::from_vec(x_vec, (2, 3, cols), &dev).unwrap();
        let yq = q_lin
            .forward(&x)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let yd = d_lin
            .forward(&x)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for (a, b) in yq.iter().zip(yd.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "quant vs deq linear mismatch: {a} vs {b}"
            );
        }
    }

    #[test]
    fn int8_engram_table_compact_storage_and_lookup() {
        let num_rows = 127;
        let head_dim = 32;
        let w: Vec<f32> = (0..num_rows * head_dim)
            .map(|i| ((i as f32) * 0.05).sin())
            .collect();
        let tbl = EngramTable::quantize_rowwise_int8(&w, num_rows, head_dim).unwrap();
        assert!(tbl.is_int8());
        // Compact INT8 storage is ~3.5x smaller than fp32.
        assert!(tbl.storage_bytes() < num_rows * head_dim * 2);

        let rows = tbl.gather_rows_f32(&[0, 42, 126]).unwrap();
        assert_eq!(rows.len(), 3 * head_dim);
        for (i, &r) in [0usize, 42, 126].iter().enumerate() {
            for d in 0..head_dim {
                let orig = w[r * head_dim + d];
                let got = rows[i * head_dim + d];
                assert!(
                    (orig - got).abs() < 0.015,
                    "INT8 row {r} dim {d}: orig={orig}, got={got}"
                );
            }
        }
    }

    #[test]
    fn affine_quant_rejects_malformed_bits_group_size_and_divisibility() {
        let dev = Device::Cpu;
        // bits = 0 must return Err rather than panicking with division by zero.
        assert!(
            LinearLayer::affine_quant(vec![], vec![], vec![], 4, 32, 0, 32, None, dev.clone())
                .is_err()
        );
        // Unsupported bit width (3).
        assert!(
            LinearLayer::affine_quant(vec![], vec![], vec![], 4, 32, 3, 32, None, dev.clone())
                .is_err()
        );
        // group_size = 0 must return Err rather than panicking with division by zero.
        assert!(
            LinearLayer::affine_quant(vec![], vec![], vec![], 4, 32, 4, 0, None, dev.clone())
                .is_err()
        );
        // in_features not divisible by group_size.
        assert!(LinearLayer::affine_quant(
            vec![0; 16],
            vec![],
            vec![],
            4,
            32,
            4,
            12,
            None,
            dev.clone()
        )
        .is_err());
        // in_features not divisible by 32/bits (for bits=4, per_word=8; in_features=12).
        assert!(LinearLayer::affine_quant(vec![], vec![], vec![], 4, 12, 4, 4, None, dev).is_err());
    }

    #[test]
    fn dense_with_precision_f16_bf16_matches_f32_within_tolerance() {
        let dev = Device::Cpu;
        let rows = 16;
        let cols = 64;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.03).sin() * 0.5)
            .collect();
        let x_vec: Vec<f32> = (0..2 * cols).map(|i| ((i as f32) * 0.07).cos()).collect();
        let w_t = Tensor::from_vec(w, (rows, cols), &dev).unwrap();
        let x = Tensor::from_vec(x_vec, (2, cols), &dev).unwrap();

        let l_f32 =
            LinearLayer::dense_with_precision(w_t.clone(), None, WeightPrecision::F32).unwrap();
        let y_f32 = l_f32
            .forward(&x)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let ref_scale = y_f32.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        for (prec, rel_tol) in [(WeightPrecision::F16, 5e-3), (WeightPrecision::BF16, 2e-2)] {
            let l_low = LinearLayer::dense_with_precision(w_t.clone(), None, prec).unwrap();
            let y_low = l_low
                .forward(&x)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let max_rel = y_f32
                .iter()
                .zip(y_low.iter())
                .map(|(a, b)| (a - b).abs() / ref_scale)
                .fold(0.0f32, f32::max);
            assert!(max_rel < rel_tol, "{prec:?} max_rel={max_rel} >= {rel_tol}");
        }
    }

    #[test]
    fn affine_quant_cpu_bf16_and_zero_cols_are_safe() {
        let dev = Device::Cpu;
        // Zero cols / rows must return empty without panicking in rayon par_chunks_mut.
        assert!(dequantize_mlx_affine(&[], &[], &[], 4, 0, 4, 64)
            .unwrap()
            .is_empty());

        let rows = 8;
        let cols = 64;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.04).sin() * 0.3)
            .collect();
        let (packed, scales, biases) = mlx_affine_quantize(&w, rows, cols, 4, 64).unwrap();
        let x = Tensor::from_vec(vec![0.25f32; cols], (1, cols), &dev).unwrap();

        let q_bf16 = LinearLayer::affine_quant_with_precision(
            packed,
            scales,
            biases,
            rows,
            cols,
            4,
            64,
            None,
            dev,
            WeightPrecision::BF16,
        )
        .unwrap();
        let y = q_bf16.forward(&x).unwrap();
        assert_eq!(y.dims(), &[1, rows]);
        let vals = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()));
    }
}

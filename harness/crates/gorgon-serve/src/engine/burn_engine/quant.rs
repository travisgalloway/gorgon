//! Safe weight loading for `BurnGorgonEngine`: W4A16/W8A16 (`group_size=64`) packed `u32`
//! with packed `f16` `(scale, bias)` pairs, compact per-row symmetric INT8 Engram tables,
//! 3D-packed MoE expert buffers, and dense `fp32`/`bf16`/`fp16` `.safetensors` checkpoints.

use std::collections::HashMap;
use std::path::Path;

use gorgon_kernels::w4_gemv::{dense_f32_gemv_cpu, w4_affine_g64_gemv_cpu, w8_affine_g64_gemv_cpu};
use gorgon_kernels::{pack_f16_pair, unpack_f16_pair};
use half::{bf16, f16};
use rayon::prelude::*;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;

use crate::engine::config::QuantConfig;
use crate::error::{Result, ServeError};

/// Compute / storage precision for linear layer weights and GPU recurrent/KV caches in `gorgon-serve`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightPrecision {
    #[default]
    F32,
    F16,
    BF16,
}

impl WeightPrecision {
    /// Select the fastest safe default precision for `device` (`f16` on Metal/CUDA, `f32` on CPU).
    pub fn default_for_device(device: BurnDevice) -> Self {
        match device {
            BurnDevice::Metal | BurnDevice::Cuda => Self::F16,
            BurnDevice::Cpu => Self::F32,
        }
    }
}

/// Target compute device for `BurnGorgonEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BurnDevice {
    #[default]
    Cpu,
    Metal,
    Cuda,
}

impl BurnDevice {
    /// Validate that the requested `BurnDevice` is enabled in the current binary's Cargo features.
    pub fn validate_compiled(self) -> Result<()> {
        match self {
            Self::Cpu => Ok(()),
            Self::Metal => {
                #[cfg(feature = "burn-metal")]
                {
                    Ok(())
                }
                #[cfg(not(feature = "burn-metal"))]
                {
                    Err(ServeError::BadRequest(
                        "Metal backend requested (`--device metal`), \
                         but this binary was built without `--features metal` (or `--features burn-metal`); \
                         rebuild with `cargo build --features metal`"
                            .to_string(),
                    ))
                }
            }
            Self::Cuda => {
                #[cfg(feature = "burn-cuda")]
                {
                    Ok(())
                }
                #[cfg(not(feature = "burn-cuda"))]
                {
                    Err(ServeError::BadRequest(
                        "CUDA backend requested (`--device cuda`), \
                         but this binary was built without `--features cuda` (or `--features burn-cuda`); \
                         rebuild with `cargo build --features cuda`"
                            .to_string(),
                    ))
                }
            }
        }
    }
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

/// Extract a floating-point `TensorView` as `Vec<f16>` without intermediate `f32` loss for `F16`.
fn view_to_f16_vec(name: &str, view: &TensorView<'_>) -> Result<(Vec<f16>, Vec<usize>)> {
    let data = view.data();
    let vals: Vec<f16> = match view.dtype() {
        StDtype::F16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c))
            .collect(),
        StDtype::F32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f16::from_f32(f32::from_le_bytes(c)))
            .collect(),
        StDtype::BF16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_f32(bf16::from_le_bytes(c).to_f32()))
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

/// Pack parallel `(scales, biases)` slices of `f16` into `Vec<u32>` via `gorgon_kernels::pack_f16_pair`.
pub fn pack_sb_f16_pairs(scales: &[f16], biases: &[f16]) -> Result<Vec<u32>> {
    if scales.len() != biases.len() {
        return Err(ServeError::InvalidWeight {
            name: "scales/biases".to_string(),
            detail: format!(
                "scales length {} != biases length {}",
                scales.len(),
                biases.len()
            ),
        });
    }
    Ok(scales
        .iter()
        .zip(biases.iter())
        .map(|(&s, &b)| pack_f16_pair(s, b))
        .collect())
}

/// Portable CPU linear layer supporting packed W4A16 (`group_size=64`), packed W8A16
/// (`group_size=64`), and dense `f32` storage.
#[derive(Debug, Clone)]
pub enum CpuLinear {
    W4G64 {
        packed: Vec<u32>,
        sb_packed: Vec<u32>,
        bias: Option<Vec<f32>>,
        out_features: usize,
        in_features: usize,
    },
    W8G64 {
        packed: Vec<u32>,
        sb_packed: Vec<u32>,
        bias: Option<Vec<f32>>,
        out_features: usize,
        in_features: usize,
    },
    Dense {
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        out_features: usize,
        in_features: usize,
    },
}

impl CpuLinear {
    pub fn out_features(&self) -> usize {
        match self {
            Self::W4G64 { out_features, .. }
            | Self::W8G64 { out_features, .. }
            | Self::Dense { out_features, .. } => *out_features,
        }
    }

    pub fn in_features(&self) -> usize {
        match self {
            Self::W4G64 { in_features, .. }
            | Self::W8G64 { in_features, .. }
            | Self::Dense { in_features, .. } => *in_features,
        }
    }

    /// Single-vector GEMV: `x: [in_features]` -> `[out_features]`.
    pub fn gemv(&self, x: &[f32]) -> Vec<f32> {
        match self {
            Self::W4G64 {
                packed,
                sb_packed,
                bias,
                out_features,
                in_features,
            } => {
                let mut out =
                    w4_affine_g64_gemv_cpu(x, packed, sb_packed, *out_features, *in_features);
                if let Some(b) = bias {
                    for (o, &bv) in out.iter_mut().zip(b.iter()) {
                        *o += bv;
                    }
                }
                out
            }
            Self::W8G64 {
                packed,
                sb_packed,
                bias,
                out_features,
                in_features,
            } => {
                let mut out =
                    w8_affine_g64_gemv_cpu(x, packed, sb_packed, *out_features, *in_features);
                if let Some(b) = bias {
                    for (o, &bv) in out.iter_mut().zip(b.iter()) {
                        *o += bv;
                    }
                }
                out
            }
            Self::Dense {
                weight,
                bias,
                out_features,
                in_features,
            } => dense_f32_gemv_cpu(x, weight, bias.as_deref(), *out_features, *in_features),
        }
    }
}

/// Host-accessible token embedding table that dequantizes only the single requested token row
/// on lookup (zero full-table materialization for quantized embeddings).
#[derive(Debug, Clone)]
pub enum BurnEmbedding {
    W8G64 {
        packed: Vec<u32>,
        sb_packed: Vec<u32>,
        vocab_size: usize,
        d_model: usize,
    },
    W4G64 {
        packed: Vec<u32>,
        sb_packed: Vec<u32>,
        vocab_size: usize,
        d_model: usize,
    },
    Dense {
        weight: Vec<f32>,
        vocab_size: usize,
        d_model: usize,
    },
}

impl BurnEmbedding {
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::W8G64 { vocab_size, .. }
            | Self::W4G64 { vocab_size, .. }
            | Self::Dense { vocab_size, .. } => *vocab_size,
        }
    }

    pub fn d_model(&self) -> usize {
        match self {
            Self::W8G64 { d_model, .. }
            | Self::W4G64 { d_model, .. }
            | Self::Dense { d_model, .. } => *d_model,
        }
    }

    /// Look up and dequantize a single token row `[d_model]`.
    pub fn lookup_row(&self, token_id: u32) -> Result<Vec<f32>> {
        let tid = token_id as usize;
        let v = self.vocab_size();
        if tid >= v {
            return Err(ServeError::BadRequest(format!(
                "token id {token_id} out of range for vocab_size {v}"
            )));
        }
        match self {
            Self::W8G64 {
                packed,
                sb_packed,
                d_model,
                ..
            } => {
                let d = *d_model;
                let n_words = d / 4;
                let n_groups = d / 64;
                let p_base = tid * n_words;
                let g_base = tid * n_groups;
                let mut out = vec![0.0_f32; d];
                for w_idx in 0..n_words {
                    let word = packed[p_base + w_idx];
                    let g = w_idx / 16;
                    let (s, b) = unpack_f16_pair(sb_packed[g_base + g]);
                    let c0 = w_idx * 4;
                    for k in 0..4 {
                        let q = ((word >> (k * 8)) & 0xFF) as f32;
                        out[c0 + k] = q * s + b;
                    }
                }
                Ok(out)
            }
            Self::W4G64 {
                packed,
                sb_packed,
                d_model,
                ..
            } => {
                let d = *d_model;
                let n_words = d / 8;
                let n_groups = d / 64;
                let p_base = tid * n_words;
                let g_base = tid * n_groups;
                let mut out = vec![0.0_f32; d];
                for w_idx in 0..n_words {
                    let word = packed[p_base + w_idx];
                    let g = w_idx / 8;
                    let (s, b) = unpack_f16_pair(sb_packed[g_base + g]);
                    let c0 = w_idx * 8;
                    for k in 0..8 {
                        let q = ((word >> (k * 4)) & 0xF) as f32;
                        out[c0 + k] = q * s + b;
                    }
                }
                Ok(out)
            }
            Self::Dense {
                weight, d_model, ..
            } => {
                let d = *d_model;
                Ok(weight[tid * d..(tid + 1) * d].to_vec())
            }
        }
    }

    /// Convert to a `CpuLinear` for tied `lm_head` projection.
    pub fn to_cpu_linear(&self) -> CpuLinear {
        match self {
            Self::W8G64 {
                packed,
                sb_packed,
                vocab_size,
                d_model,
            } => CpuLinear::W8G64 {
                packed: packed.clone(),
                sb_packed: sb_packed.clone(),
                bias: None,
                out_features: *vocab_size,
                in_features: *d_model,
            },
            Self::W4G64 {
                packed,
                sb_packed,
                vocab_size,
                d_model,
            } => CpuLinear::W4G64 {
                packed: packed.clone(),
                sb_packed: sb_packed.clone(),
                bias: None,
                out_features: *vocab_size,
                in_features: *d_model,
            },
            Self::Dense {
                weight,
                vocab_size,
                d_model,
            } => CpuLinear::Dense {
                weight: weight.clone(),
                bias: None,
                out_features: *vocab_size,
                in_features: *d_model,
            },
        }
    }
}

/// Single CPU SwiGLU expert (fallback when experts are dense or non-64-aligned).
#[derive(Debug, Clone)]
pub struct CpuExpert {
    pub gate: CpuLinear,
    pub up: CpuLinear,
    pub down: CpuLinear,
}

/// MoE expert storage on CPU: contiguous 3D-packed W4A16 (`n_experts + n_shared`) or per-expert fallback.
#[derive(Debug, Clone)]
pub enum CpuMoEExperts {
    PackedW4 {
        gate_packed: Vec<u32>,
        gate_sb: Vec<u32>,
        up_packed: Vec<u32>,
        up_sb: Vec<u32>,
        down_packed: Vec<u32>,
        down_sb: Vec<u32>,
        n_total: usize,
        d_in: usize,
        d_ff: usize,
        d_out: usize,
    },
    PerExpert {
        experts: Vec<CpuExpert>,
        shared_experts: Vec<CpuExpert>,
    },
}

/// Safe in-memory `.safetensors` loader for `BurnGorgonEngine` (zero `unsafe`).
pub struct BurnWeightStore {
    bytes: Vec<u8>,
    quant: Option<QuantConfig>,
}

impl BurnWeightStore {
    pub fn from_file(path: &Path, quant: Option<QuantConfig>) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let _ = SafeTensors::deserialize(&bytes)?;
        Ok(Self { bytes, quant })
    }

    pub fn from_bytes(bytes: Vec<u8>, quant: Option<QuantConfig>) -> Result<Self> {
        let _ = SafeTensors::deserialize(&bytes)?;
        Ok(Self { bytes, quant })
    }

    fn tensors(&self) -> Result<SafeTensors<'_>> {
        Ok(SafeTensors::deserialize(&self.bytes)?)
    }

    pub fn contains(&self, key: &str) -> Result<bool> {
        let st = self.tensors()?;
        Ok(st.tensor(key).is_ok())
    }

    pub fn get_f32_vec(&self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let st = self.tensors()?;
        let view = st
            .tensor(key)
            .map_err(|_| ServeError::MissingWeight(key.to_string()))?;
        view_to_f32_vec(key, &view)
    }

    /// Load a depthwise 1D conv weight normalized to flat row-major `[channels, k]`.
    /// Accepts both PyTorch `(C, 1, K)` and portable MLX `(C, K, 1)` layouts.
    pub fn get_conv1d_weight(&self, key: &str, channels: usize, k: usize) -> Result<Vec<f32>> {
        let (vals, shape) = self.get_f32_vec(key)?;
        if shape == [channels, 1, k] || shape == [channels, k, 1] {
            // Both (C, 1, K) and (C, K, 1) have identical contiguous memory layout [C * K]!
            Ok(vals)
        } else {
            Err(ServeError::InvalidWeight {
                name: key.to_string(),
                detail: format!(
                    "expected ({channels}, 1, {k}) or ({channels}, {k}, 1), got {shape:?}"
                ),
            })
        }
    }

    /// Load any optional `moe_route_bias.{layer_idx}` tensors.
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

    /// Load an Engram table preserving compact per-row symmetric INT8 storage when present.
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

    /// Detect quant bit-width for `module_path` from `quant.targets`.
    fn quant_bits(&self, module_path: &str) -> Option<u8> {
        self.quant
            .as_ref()
            .and_then(|q| q.targets.get(module_path).copied())
    }

    fn group_size(&self) -> usize {
        self.quant.as_ref().map_or(64, |q| q.group_size)
    }

    /// Load a linear layer into `CpuLinear` without materializing W4/W8 `group_size=64` weights.
    pub fn get_linear_cpu(&self, module_path: &str, has_bias: bool) -> Result<CpuLinear> {
        let st = self.tensors()?;
        let w_key = format!("{module_path}.weight");
        let b_key = format!("{module_path}.bias");
        let bias = if has_bias {
            Some(self.get_f32_vec(&b_key)?.0)
        } else {
            None
        };

        if let Some(bits) = self.quant_bits(module_path) {
            let gs = self.group_size();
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
            if w_shape.len() != 2 || s_view.shape().len() != 2 {
                return Err(ServeError::InvalidWeight {
                    name: w_key,
                    detail: "quantized linear weights/scales must be 2D".to_string(),
                });
            }
            let out_features = w_shape[0];
            let in_features = s_view.shape()[1] * gs;

            if gs == 64 && in_features.is_multiple_of(64) && matches!(bits, 4 | 8) {
                let (scales_f16, _) = view_to_f16_vec(&s_key, &s_view)?;
                let (biases_f16, _) = view_to_f16_vec(&bi_key, &bi_view)?;
                let sb_packed = pack_sb_f16_pairs(&scales_f16, &biases_f16)?;
                if bits == 4 {
                    return Ok(CpuLinear::W4G64 {
                        packed,
                        sb_packed,
                        bias,
                        out_features,
                        in_features,
                    });
                }
                return Ok(CpuLinear::W8G64 {
                    packed,
                    sb_packed,
                    bias,
                    out_features,
                    in_features,
                });
            }

            // Fallback for non-64 group_size or 2-bit quant in synthetic fixtures.
            let (scales_f32, _) = view_to_f32_vec(&s_key, &s_view)?;
            let (biases_f32, _) = view_to_f32_vec(&bi_key, &bi_view)?;
            let weight = dequantize_mlx_affine(
                &packed,
                &scales_f32,
                &biases_f32,
                out_features,
                in_features,
                bits,
                gs,
            )?;
            return Ok(CpuLinear::Dense {
                weight,
                bias,
                out_features,
                in_features,
            });
        }

        let (weight, shape) = self.get_f32_vec(&w_key)?;
        if shape.len() != 2 {
            return Err(ServeError::InvalidWeight {
                name: w_key,
                detail: format!("expected 2D linear weight, got {shape:?}"),
            });
        }
        Ok(CpuLinear::Dense {
            weight,
            bias,
            out_features: shape[0],
            in_features: shape[1],
        })
    }

    /// Load `embedding` into `BurnEmbedding` (zero full-table materialization for W8/W4 `g64`).
    pub fn get_embedding(&self, module_path: &str) -> Result<BurnEmbedding> {
        let lin = self.get_linear_cpu(module_path, false)?;
        match lin {
            CpuLinear::W8G64 {
                packed,
                sb_packed,
                out_features,
                in_features,
                ..
            } => Ok(BurnEmbedding::W8G64 {
                packed,
                sb_packed,
                vocab_size: out_features,
                d_model: in_features,
            }),
            CpuLinear::W4G64 {
                packed,
                sb_packed,
                out_features,
                in_features,
                ..
            } => Ok(BurnEmbedding::W4G64 {
                packed,
                sb_packed,
                vocab_size: out_features,
                d_model: in_features,
            }),
            CpuLinear::Dense {
                weight,
                out_features,
                in_features,
                ..
            } => Ok(BurnEmbedding::Dense {
                weight,
                vocab_size: out_features,
                d_model: in_features,
            }),
        }
    }

    /// Load all `n_experts + n_shared` MoE experts at `prefix`, packing them into contiguous
    /// 3D W4A16 buffers when all experts are W4A16 `group_size=64` (and `d_in`/`d_ff` are multiples
    /// of 64) and `has_latent == false` (note: when `moe_latent_dim` is set, shared experts still
    /// take `d_model` while routed experts take `d_latent`, so we only merge shared experts into
    /// the 3D buffer when `d_routed == d_model`).
    pub fn get_moe_experts_cpu(
        &self,
        prefix: &str,
        n_experts: usize,
        n_shared: usize,
        merge_shared: bool,
    ) -> Result<CpuMoEExperts> {
        let mut experts = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let ep = format!("{prefix}.experts.{e}");
            experts.push(CpuExpert {
                gate: self.get_linear_cpu(&format!("{ep}.gate"), false)?,
                up: self.get_linear_cpu(&format!("{ep}.up"), false)?,
                down: self.get_linear_cpu(&format!("{ep}.down"), false)?,
            });
        }
        let mut shared_experts = Vec::with_capacity(n_shared);
        for s in 0..n_shared {
            let sp = format!("{prefix}.shared_experts.{s}");
            shared_experts.push(CpuExpert {
                gate: self.get_linear_cpu(&format!("{sp}.gate"), false)?,
                up: self.get_linear_cpu(&format!("{sp}.up"), false)?,
                down: self.get_linear_cpu(&format!("{sp}.down"), false)?,
            });
        }

        let all_w4 = experts.iter().all(|e| {
            matches!(e.gate, CpuLinear::W4G64 { .. })
                && matches!(e.up, CpuLinear::W4G64 { .. })
                && matches!(e.down, CpuLinear::W4G64 { .. })
        }) && (!merge_shared
            || shared_experts.iter().all(|e| {
                matches!(e.gate, CpuLinear::W4G64 { .. })
                    && matches!(e.up, CpuLinear::W4G64 { .. })
                    && matches!(e.down, CpuLinear::W4G64 { .. })
            }));

        if all_w4 && !experts.is_empty() && (merge_shared || n_shared == 0) {
            let d_in = experts[0].gate.in_features();
            let d_ff = experts[0].gate.out_features();
            let d_out = experts[0].down.out_features();
            let dims_match = experts.iter().chain(shared_experts.iter()).all(|e| {
                e.gate.in_features() == d_in
                    && e.gate.out_features() == d_ff
                    && e.up.in_features() == d_in
                    && e.up.out_features() == d_ff
                    && e.down.in_features() == d_ff
                    && e.down.out_features() == d_out
            });
            if dims_match && d_in.is_multiple_of(64) && d_ff.is_multiple_of(64) {
                let n_total = n_experts + n_shared;
                let mut gate_packed = Vec::with_capacity(n_total * d_ff * (d_in / 8));
                let mut gate_sb = Vec::with_capacity(n_total * d_ff * (d_in / 64));
                let mut up_packed = Vec::with_capacity(n_total * d_ff * (d_in / 8));
                let mut up_sb = Vec::with_capacity(n_total * d_ff * (d_in / 64));
                let mut down_packed = Vec::with_capacity(n_total * d_out * (d_ff / 8));
                let mut down_sb = Vec::with_capacity(n_total * d_out * (d_ff / 64));

                for exp in experts.into_iter().chain(shared_experts) {
                    if let (
                        CpuLinear::W4G64 {
                            packed: gp,
                            sb_packed: gs,
                            ..
                        },
                        CpuLinear::W4G64 {
                            packed: up,
                            sb_packed: us,
                            ..
                        },
                        CpuLinear::W4G64 {
                            packed: dp,
                            sb_packed: ds,
                            ..
                        },
                    ) = (exp.gate, exp.up, exp.down)
                    {
                        gate_packed.extend_from_slice(&gp);
                        gate_sb.extend_from_slice(&gs);
                        up_packed.extend_from_slice(&up);
                        up_sb.extend_from_slice(&us);
                        down_packed.extend_from_slice(&dp);
                        down_sb.extend_from_slice(&ds);
                    }
                }
                return Ok(CpuMoEExperts::PackedW4 {
                    gate_packed,
                    gate_sb,
                    up_packed,
                    up_sb,
                    down_packed,
                    down_sb,
                    n_total,
                    d_in,
                    d_ff,
                    d_out,
                });
            }
        }

        Ok(CpuMoEExperts::PerExpert {
            experts,
            shared_experts,
        })
    }
}

/// GPU tensor helpers and on-device quantized linear / MoE expert storage for CubeCL runtimes.
#[cfg(any(feature = "burn-metal", feature = "burn-cuda"))]
pub mod gpu {
    use burn::tensor::{Int, Tensor, TensorData};
    use burn_cubecl::tensor::CubeTensor;
    use burn_cubecl::{CubeBackend, CubeRuntime};
    use cubecl::prelude::CubeElement;
    use gorgon_kernels::common::gpu::launch_vec_add_inplace;
    use gorgon_kernels::w4_gemv::gpu::{
        launch_dense_f32_gemm_m, launch_dense_f32_gemv_epilogue, launch_w4_affine_g64_gemm_m,
        launch_w4_affine_g64_gemv_epilogue, launch_w8_affine_g64_gemm_m,
        launch_w8_affine_g64_gemv_epilogue,
    };

    use super::{BurnWeightStore, CpuLinear, CpuMoEExperts};
    use crate::error::{Result, ServeError};

    pub type RawCube<R> = CubeBackend<R, f32, i32, u32>;

    pub fn upload_f32<R: CubeRuntime>(data: &[f32], dev: &R::Device) -> CubeTensor<R> {
        Tensor::<RawCube<R>, 1>::from_data(TensorData::new(data.to_vec(), [data.len()]), dev)
            .into_primitive()
            .tensor()
    }

    pub fn upload_u32<R: CubeRuntime>(data: &[u32], dev: &R::Device) -> CubeTensor<R> {
        let as_i32: Vec<i32> = data.iter().map(|&v| v as i32).collect();
        Tensor::<RawCube<R>, 1, Int>::from_data(TensorData::new(as_i32, [data.len()]), dev)
            .into_primitive()
    }

    pub fn upload_i32<R: CubeRuntime>(data: &[i32], dev: &R::Device) -> CubeTensor<R> {
        Tensor::<RawCube<R>, 1, Int>::from_data(TensorData::new(data.to_vec(), [data.len()]), dev)
            .into_primitive()
    }

    pub fn zeros_f32<R: CubeRuntime>(len: usize, dev: &R::Device) -> CubeTensor<R> {
        Tensor::<RawCube<R>, 1>::zeros([len.max(1)], dev)
            .into_primitive()
            .tensor()
    }

    pub fn zeros_i32<R: CubeRuntime>(len: usize, dev: &R::Device) -> CubeTensor<R> {
        Tensor::<RawCube<R>, 1, Int>::zeros([len.max(1)], dev).into_primitive()
    }

    pub fn read_f32<R: CubeRuntime>(t: &CubeTensor<R>, len: usize) -> Result<Vec<f32>> {
        let bytes = t
            .client
            .read_one(t.handle.clone())
            .map_err(|e| ServeError::State(format!("CubeCL read_one f32 failed: {e:?}")))?;
        let slice = f32::from_bytes(&bytes);
        Ok(slice[..len.min(slice.len())].to_vec())
    }

    pub fn read_i32<R: CubeRuntime>(t: &CubeTensor<R>, len: usize) -> Result<Vec<i32>> {
        let bytes = t
            .client
            .read_one(t.handle.clone())
            .map_err(|e| ServeError::State(format!("CubeCL read_one i32 failed: {e:?}")))?;
        let slice = i32::from_bytes(&bytes);
        Ok(slice[..len.min(slice.len())].to_vec())
    }

    /// Allocate a zero-initialized packed `f16x2` (`u32`) GPU buffer holding `n_elems` half-precision values.
    pub fn zeros_f16_packed<R: CubeRuntime>(n_elems: usize, dev: &R::Device) -> CubeTensor<R> {
        zeros_i32(n_elems.div_ceil(2), dev)
    }

    /// Upload an `f32` slice to GPU as packed `f16x2` (`u32`) words (2 bytes/element).
    /// Clamps finite values safely to IEEE-754 binary16 range `[-65504.0, 65504.0]`.
    pub fn upload_f32_as_f16_packed<R: CubeRuntime>(
        data: &[f32],
        dev: &R::Device,
    ) -> CubeTensor<R> {
        if data.is_empty() {
            return zeros_i32(1, dev);
        }
        let clamp_f16 = |v: f32| {
            if v.is_finite() {
                half::f16::from_f32(v.clamp(-65504.0, 65504.0))
            } else {
                half::f16::from_f32(v)
            }
        };
        let n_words = data.len().div_ceil(2);
        let mut words = Vec::with_capacity(n_words);
        for chunk in data.chunks(2) {
            let a = clamp_f16(chunk[0]);
            let b = if chunk.len() > 1 {
                clamp_f16(chunk[1])
            } else {
                half::f16::ZERO
            };
            words.push(gorgon_kernels::pack_f16_pair(a, b));
        }
        upload_u32(&words, dev)
    }

    /// Read back a packed `f16x2` (`u32`) GPU buffer as `n_elems` `f32` values.
    pub fn read_f16_packed_as_f32<R: CubeRuntime>(
        t: &CubeTensor<R>,
        n_elems: usize,
    ) -> Result<Vec<f32>> {
        let bytes = t
            .client
            .read_one(t.handle.clone())
            .map_err(|e| ServeError::State(format!("CubeCL read_one f16_packed failed: {e:?}")))?;
        let words = u32::from_bytes(&bytes);
        let mut out = Vec::with_capacity(n_elems);
        for &w in words.iter().take(n_elems.div_ceil(2)) {
            let (a, b) = gorgon_kernels::unpack_f16_pair(w);
            out.push(a);
            if out.len() < n_elems {
                out.push(b);
            }
        }
        Ok(out)
    }

    /// On-device linear layer storing W4/W8 weights in compact packed `u32` + `sb_packed` `u32`
    /// without full `f16`/`f32` materialization.
    pub enum GpuLinear<R: CubeRuntime> {
        W4G64 {
            packed: CubeTensor<R>,
            sb_packed: CubeTensor<R>,
            bias: Option<CubeTensor<R>>,
            out_features: usize,
            in_features: usize,
        },
        W8G64 {
            packed: CubeTensor<R>,
            sb_packed: CubeTensor<R>,
            bias: Option<CubeTensor<R>>,
            out_features: usize,
            in_features: usize,
        },
        Dense {
            weight: CubeTensor<R>,
            bias: Option<CubeTensor<R>>,
            out_features: usize,
            in_features: usize,
        },
    }

    /// Fused epilogue operation for `GpuLinear::gemv_epilogue` and `indexed_w4_moe_down_combine`.
    #[derive(Clone, Copy)]
    pub enum GemvEpilogue<'a, R: CubeRuntime> {
        /// `out[out_offset + r] = y[r]`
        Store { out_offset: usize },
        /// `out[out_offset + r] = residual[r] + y[r]`
        AddResidual {
            residual: &'a CubeTensor<R>,
            out_offset: usize,
        },
        /// `out[out_offset + r] += y[r]`
        AccumInplace { out_offset: usize },
        /// `out[r] = residual[r] + y[r]` AND `accum[accum_offset + r] = y[r]`
        AddResidualAndStoreAccum {
            residual: &'a CubeTensor<R>,
            accum: &'a CubeTensor<R>,
            accum_offset: usize,
        },
        /// `out[r] = residual[r] + y[r]` AND `accum[accum_offset + r] += y[r]`
        AddResidualAndAccumInplace {
            residual: &'a CubeTensor<R>,
            accum: &'a CubeTensor<R>,
            accum_offset: usize,
        },
    }

    impl<R: CubeRuntime> GpuLinear<R> {
        pub fn from_cpu(cpu: &CpuLinear, dev: &R::Device) -> Self {
            match cpu {
                CpuLinear::W4G64 {
                    packed,
                    sb_packed,
                    bias,
                    out_features,
                    in_features,
                } => Self::W4G64 {
                    packed: upload_u32(packed, dev),
                    sb_packed: upload_u32(sb_packed, dev),
                    bias: bias.as_ref().map(|b| upload_f32(b, dev)),
                    out_features: *out_features,
                    in_features: *in_features,
                },
                CpuLinear::W8G64 {
                    packed,
                    sb_packed,
                    bias,
                    out_features,
                    in_features,
                } => Self::W8G64 {
                    packed: upload_u32(packed, dev),
                    sb_packed: upload_u32(sb_packed, dev),
                    bias: bias.as_ref().map(|b| upload_f32(b, dev)),
                    out_features: *out_features,
                    in_features: *in_features,
                },
                CpuLinear::Dense {
                    weight,
                    bias,
                    out_features,
                    in_features,
                } => Self::Dense {
                    weight: upload_f32(weight, dev),
                    bias: bias.as_ref().map(|b| upload_f32(b, dev)),
                    out_features: *out_features,
                    in_features: *in_features,
                },
            }
        }

        pub fn load(
            store: &BurnWeightStore,
            module_path: &str,
            has_bias: bool,
            dev: &R::Device,
        ) -> Result<Self> {
            let cpu = store.get_linear_cpu(module_path, has_bias)?;
            Ok(Self::from_cpu(&cpu, dev))
        }

        pub fn out_features(&self) -> usize {
            match self {
                Self::W4G64 { out_features, .. }
                | Self::W8G64 { out_features, .. }
                | Self::Dense { out_features, .. } => *out_features,
            }
        }

        pub fn in_features(&self) -> usize {
            match self {
                Self::W4G64 { in_features, .. }
                | Self::W8G64 { in_features, .. }
                | Self::Dense { in_features, .. } => *in_features,
            }
        }

        /// Launch single-token GEMV (`x: [in_features]` -> `out`) with fused residual/BlockAttnRes
        /// epilogue and zero host syncs.
        pub fn gemv_epilogue(
            &self,
            x: &CubeTensor<R>,
            out: &CubeTensor<R>,
            dummy_bias: &CubeTensor<R>,
            epilogue: GemvEpilogue<'_, R>,
        ) {
            let (res_ref, accum_ref, out_off, accum_off, mode) = match epilogue {
                GemvEpilogue::Store { out_offset } => (x, dummy_bias, out_offset, 0, 0u32),
                GemvEpilogue::AddResidual {
                    residual,
                    out_offset,
                } => (residual, dummy_bias, out_offset, 0, 1u32),
                GemvEpilogue::AccumInplace { out_offset } => (x, dummy_bias, out_offset, 0, 2u32),
                GemvEpilogue::AddResidualAndStoreAccum {
                    residual,
                    accum,
                    accum_offset,
                } => (residual, accum, 0, accum_offset, 3u32),
                GemvEpilogue::AddResidualAndAccumInplace {
                    residual,
                    accum,
                    accum_offset,
                } => (residual, accum, 0, accum_offset, 4u32),
            };
            match self {
                Self::W4G64 {
                    packed,
                    sb_packed,
                    bias,
                    out_features,
                    in_features,
                } => {
                    if let Some(b) = bias {
                        if mode == 0 {
                            launch_w4_affine_g64_gemv_epilogue(
                                x,
                                packed,
                                sb_packed,
                                b,
                                out,
                                dummy_bias,
                                out_off,
                                0,
                                *out_features,
                                *in_features,
                                1,
                            );
                        } else {
                            assert!(
                                out_off == 0 && mode < 3,
                                "W4G64 bias not supported with non-zero out_offset or dual-output epilogue"
                            );
                            launch_w4_affine_g64_gemv_epilogue(
                                x,
                                packed,
                                sb_packed,
                                res_ref,
                                out,
                                accum_ref,
                                out_off,
                                accum_off,
                                *out_features,
                                *in_features,
                                mode,
                            );
                            launch_vec_add_inplace(out, b, *out_features);
                        }
                    } else {
                        launch_w4_affine_g64_gemv_epilogue(
                            x,
                            packed,
                            sb_packed,
                            res_ref,
                            out,
                            accum_ref,
                            out_off,
                            accum_off,
                            *out_features,
                            *in_features,
                            mode,
                        );
                    }
                }
                Self::W8G64 {
                    packed,
                    sb_packed,
                    bias,
                    out_features,
                    in_features,
                } => {
                    if let Some(b) = bias {
                        if mode == 0 {
                            launch_w8_affine_g64_gemv_epilogue(
                                x,
                                packed,
                                sb_packed,
                                b,
                                out,
                                dummy_bias,
                                out_off,
                                0,
                                *out_features,
                                *in_features,
                                1,
                            );
                        } else {
                            launch_w8_affine_g64_gemv_epilogue(
                                x,
                                packed,
                                sb_packed,
                                res_ref,
                                out,
                                accum_ref,
                                out_off,
                                accum_off,
                                *out_features,
                                *in_features,
                                mode,
                            );
                            if out_off == 0 {
                                launch_vec_add_inplace(out, b, *out_features);
                            }
                        }
                    } else {
                        launch_w8_affine_g64_gemv_epilogue(
                            x,
                            packed,
                            sb_packed,
                            res_ref,
                            out,
                            accum_ref,
                            out_off,
                            accum_off,
                            *out_features,
                            *in_features,
                            mode,
                        );
                    }
                }
                Self::Dense {
                    weight,
                    bias,
                    out_features,
                    in_features,
                } => {
                    let (b_ref, has_bias) = match bias {
                        Some(b) => (b, true),
                        None => (dummy_bias, false),
                    };
                    launch_dense_f32_gemv_epilogue(
                        x,
                        weight,
                        b_ref,
                        res_ref,
                        out,
                        accum_ref,
                        out_off,
                        accum_off,
                        *out_features,
                        *in_features,
                        has_bias,
                        mode,
                    );
                }
            }
        }

        /// Launch single-token GEMV (`x: [in_features]` -> `out: [out_features]`) with zero host syncs.
        pub fn gemv(&self, x: &CubeTensor<R>, out: &CubeTensor<R>, dummy_bias: &CubeTensor<R>) {
            self.gemv_epilogue(x, out, dummy_bias, GemvEpilogue::Store { out_offset: 0 });
        }

        /// Launch batched `M`-token (`batch_m in 2..=4`) GEMM reading weights ONCE across all `M` tokens.
        #[allow(clippy::too_many_arguments)]
        pub fn gemm_m_epilogue(
            &self,
            x: &CubeTensor<R>,
            out: &CubeTensor<R>,
            dummy_bias: &CubeTensor<R>,
            x_stride: usize,
            out_stride: usize,
            accum_stride: usize,
            batch_m: usize,
            epilogue: GemvEpilogue<'_, R>,
        ) {
            let (res_ref, accum_ref, out_off, accum_off, mode) = match epilogue {
                GemvEpilogue::Store { out_offset } => (x, dummy_bias, out_offset, 0, 0u32),
                GemvEpilogue::AddResidual {
                    residual,
                    out_offset,
                } => (residual, dummy_bias, out_offset, 0, 1u32),
                GemvEpilogue::AccumInplace { out_offset } => (x, dummy_bias, out_offset, 0, 2u32),
                GemvEpilogue::AddResidualAndStoreAccum {
                    residual,
                    accum,
                    accum_offset,
                } => (residual, accum, 0, accum_offset, 3u32),
                GemvEpilogue::AddResidualAndAccumInplace {
                    residual,
                    accum,
                    accum_offset,
                } => (residual, accum, 0, accum_offset, 4u32),
            };
            match self {
                Self::W4G64 {
                    packed,
                    sb_packed,
                    bias,
                    out_features,
                    in_features,
                } => {
                    assert!(
                        bias.is_none(),
                        "W4G64 gemm_m_epilogue does not support non-None bias"
                    );
                    launch_w4_affine_g64_gemm_m(
                        x,
                        packed,
                        sb_packed,
                        res_ref,
                        out,
                        accum_ref,
                        out_off,
                        accum_off,
                        *out_features,
                        *in_features,
                        x_stride,
                        out_stride,
                        accum_stride,
                        batch_m,
                        mode,
                    );
                }
                Self::W8G64 {
                    packed,
                    sb_packed,
                    bias,
                    out_features,
                    in_features,
                } => {
                    assert!(
                        bias.is_none(),
                        "W8G64 gemm_m_epilogue does not support non-None bias"
                    );
                    launch_w8_affine_g64_gemm_m(
                        x,
                        packed,
                        sb_packed,
                        res_ref,
                        out,
                        accum_ref,
                        out_off,
                        accum_off,
                        *out_features,
                        *in_features,
                        x_stride,
                        out_stride,
                        accum_stride,
                        batch_m,
                        mode,
                    );
                }
                Self::Dense {
                    weight,
                    bias,
                    out_features,
                    in_features,
                } => {
                    let (b_ref, has_bias) = match bias {
                        Some(b) => (b, true),
                        None => (dummy_bias, false),
                    };
                    launch_dense_f32_gemm_m(
                        x,
                        weight,
                        b_ref,
                        res_ref,
                        out,
                        accum_ref,
                        out_off,
                        accum_off,
                        *out_features,
                        *in_features,
                        x_stride,
                        out_stride,
                        accum_stride,
                        batch_m,
                        has_bias,
                        mode,
                    );
                }
            }
        }
    }

    pub struct GpuExpert<R: CubeRuntime> {
        pub gate: GpuLinear<R>,
        pub up: GpuLinear<R>,
        pub down: GpuLinear<R>,
    }

    /// Contiguous 3D-packed W4A16 MoE expert tensors on GPU.
    pub struct GpuPackedW4Experts<R: CubeRuntime> {
        pub gate_packed: CubeTensor<R>,
        pub gate_sb: CubeTensor<R>,
        pub up_packed: CubeTensor<R>,
        pub up_sb: CubeTensor<R>,
        pub down_packed: CubeTensor<R>,
        pub down_sb: CubeTensor<R>,
        pub n_total: usize,
        pub d_in: usize,
        pub d_ff: usize,
        pub d_out: usize,
    }

    /// On-device MoE expert storage: contiguous 3D-packed W4A16 buffers (`[n_total, ...]`) for
    /// 2-launch zero-host-sync `launch_indexed_w4_moe`, or per-expert fallback for dense fixtures.
    pub enum GpuMoEExperts<R: CubeRuntime> {
        PackedW4(Box<GpuPackedW4Experts<R>>),
        PerExpert {
            experts: Vec<GpuExpert<R>>,
            shared_experts: Vec<GpuExpert<R>>,
        },
    }

    impl<R: CubeRuntime> GpuMoEExperts<R> {
        pub fn from_cpu(cpu: &CpuMoEExperts, dev: &R::Device) -> Self {
            match cpu {
                CpuMoEExperts::PackedW4 {
                    gate_packed,
                    gate_sb,
                    up_packed,
                    up_sb,
                    down_packed,
                    down_sb,
                    n_total,
                    d_in,
                    d_ff,
                    d_out,
                } => Self::PackedW4(Box::new(GpuPackedW4Experts {
                    gate_packed: upload_u32(gate_packed, dev),
                    gate_sb: upload_u32(gate_sb, dev),
                    up_packed: upload_u32(up_packed, dev),
                    up_sb: upload_u32(up_sb, dev),
                    down_packed: upload_u32(down_packed, dev),
                    down_sb: upload_u32(down_sb, dev),
                    n_total: *n_total,
                    d_in: *d_in,
                    d_ff: *d_ff,
                    d_out: *d_out,
                })),
                CpuMoEExperts::PerExpert {
                    experts,
                    shared_experts,
                } => Self::PerExpert {
                    experts: experts
                        .iter()
                        .map(|e| GpuExpert {
                            gate: GpuLinear::from_cpu(&e.gate, dev),
                            up: GpuLinear::from_cpu(&e.up, dev),
                            down: GpuLinear::from_cpu(&e.down, dev),
                        })
                        .collect(),
                    shared_experts: shared_experts
                        .iter()
                        .map(|e| GpuExpert {
                            gate: GpuLinear::from_cpu(&e.gate, dev),
                            up: GpuLinear::from_cpu(&e.up, dev),
                            down: GpuLinear::from_cpu(&e.down, dev),
                        })
                        .collect(),
                },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use safetensors::tensor::{Dtype as StDtype, TensorView};

    use super::*;

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn f16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|&x| f16::from_f32(x).to_le_bytes())
            .collect()
    }

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
            .collect()
    }

    fn u32_bytes(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn load_w4_w8_dense_and_int8_engram_safetensors() {
        let (rows, cols) = (16usize, 128usize);
        let w4_orig: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.023).sin() * 0.5)
            .collect();
        let (w4_packed, w4_s, w4_b) = mlx_affine_quantize(&w4_orig, rows, cols, 4, 64).unwrap();

        let (vocab, d_model) = (12usize, 128usize);
        let emb_orig: Vec<f32> = (0..vocab * d_model)
            .map(|i| ((i as f32) * 0.019).cos() * 0.4)
            .collect();
        let (w8_packed, w8_s, w8_b) =
            mlx_affine_quantize(&emb_orig, vocab, d_model, 8, 64).unwrap();

        let dense_bf16: Vec<f32> = (0..8 * 16).map(|i| ((i as f32) * 0.05).sin()).collect();
        let engram_orig: Vec<f32> = (0..16 * 8).map(|i| ((i as f32) * 0.07).cos()).collect();
        let engram_tbl = EngramTable::quantize_rowwise_int8(&engram_orig, 16, 8).unwrap();
        let (eng_i8_bytes, eng_scales_bytes) = match &engram_tbl {
            EngramTable::Int8 {
                weights, scales, ..
            } => (
                weights.iter().map(|&x| x as u8).collect::<Vec<u8>>(),
                f16_bytes(scales),
            ),
            _ => unreachable!(),
        };

        let w4_p_b = u32_bytes(&w4_packed);
        let w4_s_b = f16_bytes(&w4_s);
        let w4_b_b = f16_bytes(&w4_b);
        let w8_p_b = u32_bytes(&w8_packed);
        let w8_s_b = f16_bytes(&w8_s);
        let w8_b_b = f16_bytes(&w8_b);
        let d_bf16_b = bf16_bytes(&dense_bf16);
        let bias_b = f32_bytes(&vec![0.1_f32; rows]);

        let mut tensors: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        tensors.insert(
            "proj.weight".to_string(),
            TensorView::new(StDtype::U32, vec![rows, cols / 8], &w4_p_b).unwrap(),
        );
        tensors.insert(
            "proj.scales".to_string(),
            TensorView::new(StDtype::F16, vec![rows, cols / 64], &w4_s_b).unwrap(),
        );
        tensors.insert(
            "proj.biases".to_string(),
            TensorView::new(StDtype::F16, vec![rows, cols / 64], &w4_b_b).unwrap(),
        );
        tensors.insert(
            "proj.bias".to_string(),
            TensorView::new(StDtype::F32, vec![rows], &bias_b).unwrap(),
        );
        tensors.insert(
            "embedding.weight".to_string(),
            TensorView::new(StDtype::U32, vec![vocab, d_model / 4], &w8_p_b).unwrap(),
        );
        tensors.insert(
            "embedding.scales".to_string(),
            TensorView::new(StDtype::F16, vec![vocab, d_model / 64], &w8_s_b).unwrap(),
        );
        tensors.insert(
            "embedding.biases".to_string(),
            TensorView::new(StDtype::F16, vec![vocab, d_model / 64], &w8_b_b).unwrap(),
        );
        tensors.insert(
            "dense_bf16.weight".to_string(),
            TensorView::new(StDtype::BF16, vec![8, 16], &d_bf16_b).unwrap(),
        );
        tensors.insert(
            "engram_blocks.0.engram_tables.0.weight".to_string(),
            TensorView::new(StDtype::I8, vec![16, 8], &eng_i8_bytes).unwrap(),
        );
        tensors.insert(
            "engram_blocks.0.engram_tables.0.scales".to_string(),
            TensorView::new(StDtype::F16, vec![16], &eng_scales_bytes).unwrap(),
        );

        let st_bytes = safetensors::serialize(&tensors, &None).unwrap();
        let mut targets = BTreeMap::new();
        targets.insert("proj".to_string(), 4u8);
        targets.insert("embedding".to_string(), 8u8);
        let qcfg = QuantConfig {
            mode: "affine".to_string(),
            group_size: 64,
            targets,
            engram_int8: None,
        };
        let store = BurnWeightStore::from_bytes(st_bytes, Some(qcfg)).unwrap();

        // 1. W4A16 linear load + GEMV parity vs dequantized reference
        let lin = store.get_linear_cpu("proj", true).unwrap();
        assert!(matches!(lin, CpuLinear::W4G64 { .. }));
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.031).sin()).collect();
        let got = lin.gemv(&x);
        let s_f16_f32: Vec<f32> = w4_s.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let b_f16_f32: Vec<f32> = w4_b.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let deq =
            dequantize_mlx_affine(&w4_packed, &s_f16_f32, &b_f16_f32, rows, cols, 4, 64).unwrap();
        let exp = dense_f32_gemv_cpu(&x, &deq, Some(&vec![0.1_f32; rows]), rows, cols);
        let scale = exp.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
        let max_rel = got
            .iter()
            .zip(exp.iter())
            .map(|(a, b)| (a - b).abs() / scale)
            .fold(0.0_f32, f32::max);
        assert!(max_rel < 1e-5, "W4A16 GEMV parity mismatch: {max_rel}");

        // 2. W8A16 embedding single-row lookup without full materialization
        let emb = store.get_embedding("embedding").unwrap();
        assert!(matches!(emb, BurnEmbedding::W8G64 { .. }));
        let row5 = emb.lookup_row(5).unwrap();
        let es_f16: Vec<f32> = w8_s.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let eb_f16: Vec<f32> = w8_b.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let emb_deq =
            dequantize_mlx_affine(&w8_packed, &es_f16, &eb_f16, vocab, d_model, 8, 64).unwrap();
        let exp_row5 = &emb_deq[5 * d_model..6 * d_model];
        let emb_err = row5
            .iter()
            .zip(exp_row5.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            emb_err < 1e-5,
            "W8A16 embedding row lookup mismatch: {emb_err}"
        );

        // 3. Dense BF16 load
        let d_lin = store.get_linear_cpu("dense_bf16", false).unwrap();
        assert!(matches!(d_lin, CpuLinear::Dense { .. }));
        assert_eq!(d_lin.out_features(), 8);
        assert_eq!(d_lin.in_features(), 16);

        // 4. Compact INT8 Engram table load
        let tbl = store
            .get_engram_table("engram_blocks.0.engram_tables.0")
            .unwrap();
        assert!(tbl.is_int8());
        let gathered = tbl.gather_rows_f32(&[3, 12]).unwrap();
        assert_eq!(gathered.len(), 16);
        assert!(gathered.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn burn_device_validation_matches_compiled_features() {
        assert!(BurnDevice::Cpu.validate_compiled().is_ok());
        #[cfg(not(feature = "burn-metal"))]
        assert!(BurnDevice::Metal.validate_compiled().is_err());
        #[cfg(feature = "burn-metal")]
        assert!(BurnDevice::Metal.validate_compiled().is_ok());
        #[cfg(not(feature = "burn-cuda"))]
        assert!(BurnDevice::Cuda.validate_compiled().is_err());
    }

    #[test]
    fn mlx_affine_w4_roundtrip_and_zero_cols() {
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

        // Zero cols must return empty without panicking in rayon par_chunks_mut.
        assert!(dequantize_mlx_affine(&[], &[], &[], 4, 0, 4, 64)
            .unwrap()
            .is_empty());
        // Malformed bits / group_size rejected cleanly.
        assert!(dequantize_mlx_affine(&[], &[], &[], 4, 32, 0, 32).is_err());
        assert!(dequantize_mlx_affine(&[], &[], &[], 4, 32, 3, 32).is_err());
        assert!(dequantize_mlx_affine(&[], &[], &[], 4, 32, 4, 0).is_err());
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
}

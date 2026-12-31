//! Gorgon `0.1.0` optimizer & balancing primitives:
//! - Exact `is_muon_param` partition matching `src/model/blocks.py:1169-1192`
//! - 5-step quintic Polar Express / Newton-Schulz orthogonalization (`cuda_muon.py`)
//! - `WsdSchedule` (Warmup-Stable-Decay with linear/sqrt/cosine decay)
//! - Loss-Free / ID `MoEBalancer` (`src/train/moe_balance.py`)

use std::collections::{BTreeMap, HashMap};

use burn::module::ParamId;
use burn::prelude::*;
use burn::tensor::{FloatDType, TensorData};
use safetensors::SafeTensors;

use crate::model::{insert_tensor, read_st_f32};
use crate::{Result, TrainError};

const MUON_EXCLUDE_EXACT: &[&str] = &["embedding.weight", "lm_head.weight"];
const MUON_EXCLUDE_SUFFIX: &[&str] = &[
    ".in_proj.weight",
    ".x_proj.weight",
    ".dt_proj.weight",
    ".router.weight",
];

/// Exact Rust port of `src/model/blocks.py::is_muon_param`.
///
/// Routes 2D hidden weight matrices (and 3D fused expert tensors `w_gate_up`/`w_down`)
/// to Muon, while keeping Mamba `in_proj`/`x_proj` (per *Muon Meets Mamba*, arXiv:2608.03941),
/// embeddings, LM head, router, `dt_proj`, `attn_res.*`, Engram tables, 1D norms/biases,
/// and 3D conv weights on AdamW.
pub fn is_muon_param(name: &str, ndim: usize) -> bool {
    if ndim == 3 && (name.ends_with(".experts.w_gate_up") || name.ends_with(".experts.w_down")) {
        return true;
    }
    if ndim != 2 {
        return false;
    }
    if name.starts_with("attn_res.") || name.contains(".attn_res.") {
        return false;
    }
    if MUON_EXCLUDE_EXACT.contains(&name) {
        return false;
    }
    if MUON_EXCLUDE_SUFFIX.iter().any(|suf| name.ends_with(suf)) {
        return false;
    }
    if name.contains("engram_tables") {
        return false;
    }
    true
}

/// Minimax-optimal Polar Express quintic coefficients (Amsel et al., arXiv:2505.16932),
/// matching `src/model/cuda_muon.py::_POLAR_EXPRESS_COEFFS`.
#[allow(clippy::excessive_precision)]
const POLAR_EXPRESS_COEFFS: [(f32, f32, f32); 5] = [
    (8.156_554_5, -22.483_294, 15.878_77),
    (4.042_93, -2.808_917_5, 0.500_017_8),
    (3.891_667_8, -2.772_484, 0.506_064_83),
    (3.285_753_7, -2.368_129_3, 0.464_490_23),
    (2.346_541_4, -1.709_782_8, 0.423_235_5),
];

/// 5-step minimax-optimal Polar Express orthogonalization of a 2D gradient/momentum matrix
/// in `FloatDType::F32` with `1.02 * ||X||_F + 1e-7` pre-scaling (`cuda_muon.py::_polar_express`).
pub fn polar_express_ns5<B: Backend>(g: Tensor<B, 2>, steps: usize) -> Tensor<B, 2> {
    let orig_dtype: FloatDType = g.dtype().into();
    let [rows, cols] = g.dims();
    let transposed = rows > cols;
    let g32 = g.cast(FloatDType::F32);
    let mut x = if transposed { g32.transpose() } else { g32 };

    let norm = (x.clone() * x.clone()).sum().sqrt() * 1.02 + 1e-7;
    x = x / norm.unsqueeze_dim::<2>(0);

    for i in 0..steps.max(1) {
        let (a, b_coeff, c) = POLAR_EXPRESS_COEFFS[i.min(POLAR_EXPRESS_COEFFS.len() - 1)];
        let a_mat = x.clone().matmul(x.clone().transpose()); // (r, r)
        let a2 = a_mat.clone().matmul(a_mat.clone());
        let b_mat = a_mat * b_coeff + a2 * c;
        x = x.clone() * a + b_mat.matmul(x);
    }

    let out = if transposed { x.transpose() } else { x };
    if orig_dtype != FloatDType::F32 {
        out.cast(orig_dtype)
    } else {
        out
    }
}

/// Moonlight RMS update-norm scaling (`0.2 * sqrt(max(m, n))`) or standard aspect-ratio scaling.
pub fn muon_rms_scale(rows: usize, cols: usize, moonlight_rms: bool) -> f32 {
    if moonlight_rms {
        0.2 * (rows.max(cols) as f32).sqrt()
    } else {
        ((rows as f32 / cols.max(1) as f32).max(1.0)).sqrt()
    }
}

/// Configuration for the Muon 2D orthogonalized optimizer group (`cuda_muon.py`).
#[derive(Debug, Clone, Copy)]
pub struct MuonConfig {
    pub momentum: f32,
    pub ns_steps: usize,
    pub weight_decay: f32,
    pub moonlight_rms: bool,
    pub lr_scale: f64,
}

impl Default for MuonConfig {
    fn default() -> Self {
        Self {
            momentum: 0.95,
            ns_steps: 5,
            weight_decay: 0.1,
            moonlight_rms: true,
            lr_scale: 1.0,
        }
    }
}

/// Stateful Muon momentum & orthogonalized update helper for 2D weight matrices.
///
/// Used inside a hybrid optimizer alongside [`crate::optim::Fp32MasterAdamW`]: parameters
/// matching [`is_muon_param`] are stepped via [`MuonGroup::step_2d`], while embeddings,
/// norms, biases, Mamba `in_proj`/`x_proj`, `dt_proj`, routers, `attn_res.*`,
/// and `engram_tables` stay on AdamW.
///
/// On reduced-precision (`bf16`/`f16`) backends, `momentum` and `master_weights` are kept
/// in `FloatDType::F32` and Newton-Schulz orthogonalization runs in `f32` to prevent
/// small-update underflow.
#[derive(Debug, Default)]
pub struct MuonGroup<B: Backend> {
    pub config: MuonConfig,
    momentum: HashMap<ParamId, Tensor<B, 2>>,
    master_weights: HashMap<ParamId, Tensor<B, 2>>,
    momentum_3d: HashMap<ParamId, Tensor<B, 3>>,
    master_weights_3d: HashMap<ParamId, Tensor<B, 3>>,
}

impl<B: Backend> MuonGroup<B> {
    pub fn new(config: MuonConfig) -> Self {
        Self {
            config,
            momentum: HashMap::new(),
            master_weights: HashMap::new(),
            momentum_3d: HashMap::new(),
            master_weights_3d: HashMap::new(),
        }
    }

    /// Returns true if this `MuonGroup` tracks momentum state for `id` (2D or 3D).
    pub fn tracks_param(&self, id: ParamId) -> bool {
        self.momentum.contains_key(&id) || self.momentum_3d.contains_key(&id)
    }

    /// Apply one Muon update to a 2D weight tensor `weight` given its gradient `grad`.
    pub fn step_2d(
        &mut self,
        id: ParamId,
        weight: Tensor<B, 2>,
        grad: Tensor<B, 2>,
        base_lr: f64,
    ) -> Tensor<B, 2> {
        let compute_dtype: FloatDType = weight.dtype().into();
        let is_reduced_precision = compute_dtype != FloatDType::F32;

        let grad_f32 = grad.cast(FloatDType::F32);
        let buf = match self.momentum.remove(&id) {
            Some(prev) => prev.cast(FloatDType::F32) * self.config.momentum + grad_f32,
            None => grad_f32,
        };
        self.momentum.insert(id, buf.clone());

        let [rows, cols] = weight.dims();
        let ortho = polar_express_ns5(buf, self.config.ns_steps);
        let scale = muon_rms_scale(rows, cols, self.config.moonlight_rms);
        let lr = (base_lr * self.config.lr_scale) as f32;
        let wd_factor = 1.0 - lr * self.config.weight_decay;

        if is_reduced_precision {
            let master = match self.master_weights.remove(&id) {
                Some(prev) => prev.cast(FloatDType::F32),
                None => weight.cast(FloatDType::F32),
            };
            let updated_f32 = master * wd_factor - ortho * (lr * scale);
            self.master_weights.insert(id, updated_f32.clone());
            updated_f32.cast(compute_dtype)
        } else {
            weight * wd_factor - ortho * (lr * scale)
        }
    }

    /// Apply one Muon update to a 3D packed expert tensor `[E, rows, cols]` by running
    /// Polar Express / Newton-Schulz orthogonalization independently on each expert slice.
    pub fn step_3d(
        &mut self,
        id: ParamId,
        weight: Tensor<B, 3>,
        grad: Tensor<B, 3>,
        base_lr: f64,
    ) -> Tensor<B, 3> {
        let compute_dtype: FloatDType = weight.dtype().into();
        let is_reduced_precision = compute_dtype != FloatDType::F32;

        let grad_f32 = grad.cast(FloatDType::F32);
        let buf = match self.momentum_3d.remove(&id) {
            Some(prev) => prev.cast(FloatDType::F32) * self.config.momentum + grad_f32,
            None => grad_f32,
        };
        self.momentum_3d.insert(id, buf.clone());

        let [n_experts, rows, cols] = weight.dims();
        let mut ortho_slices = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let slice_2d = buf
                .clone()
                .slice([e..(e + 1), 0..rows, 0..cols])
                .reshape([rows, cols]);
            ortho_slices.push(polar_express_ns5(slice_2d, self.config.ns_steps));
        }
        let ortho = Tensor::stack(ortho_slices, 0);
        let scale = muon_rms_scale(rows, cols, self.config.moonlight_rms);
        let lr = (base_lr * self.config.lr_scale) as f32;
        let wd_factor = 1.0 - lr * self.config.weight_decay;

        if is_reduced_precision {
            let master = match self.master_weights_3d.remove(&id) {
                Some(prev) => prev.cast(FloatDType::F32),
                None => weight.cast(FloatDType::F32),
            };
            let updated_f32 = master * wd_factor - ortho * (lr * scale);
            self.master_weights_3d.insert(id, updated_f32.clone());
            updated_f32.cast(compute_dtype)
        } else {
            weight * wd_factor - ortho * (lr * scale)
        }
    }

    /// Serialize Muon `f32` momentum buffers and reduced-precision master weights to portable
    /// `safetensors` bytes keyed by canonical parameter name (`m.<name>`, `w.<name>`).
    pub fn export_safetensors_bytes(&self, specs: &[(ParamId, String, usize)]) -> Result<Vec<u8>> {
        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        for (id, name, rank) in specs {
            if *rank == 2 {
                if let Some(m) = self.momentum.get(id) {
                    insert_tensor(&mut tensors, &format!("m.{name}"), m.clone())?;
                }
                if let Some(w) = self.master_weights.get(id) {
                    insert_tensor(&mut tensors, &format!("w.{name}"), w.clone())?;
                }
            } else if *rank == 3 {
                if let Some(m) = self.momentum_3d.get(id) {
                    insert_tensor(&mut tensors, &format!("m.{name}"), m.clone())?;
                }
                if let Some(w) = self.master_weights_3d.get(id) {
                    insert_tensor(&mut tensors, &format!("w.{name}"), w.clone())?;
                }
            }
        }
        let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = tensors
            .iter()
            .map(|(k, (shape, data))| {
                (
                    k.clone(),
                    safetensors::tensor::TensorView::new(
                        safetensors::Dtype::F32,
                        shape.clone(),
                        data.as_slice(),
                    )
                    .expect("valid f32 safetensors view"),
                )
            })
            .collect();
        safetensors::serialize(views, &None)
            .map_err(|e| TrainError::Invalid(format!("muon state safetensors serialize: {e}")))
    }

    /// Restore Muon `f32` momentum buffers and master weights from `safetensors` bytes
    /// produced by [`Self::export_safetensors_bytes`].
    pub fn load_safetensors_bytes(
        &mut self,
        bytes: &[u8],
        specs: &[(ParamId, String, usize)],
        device: &B::Device,
    ) -> Result<()> {
        let st = SafeTensors::deserialize(bytes)
            .map_err(|e| TrainError::Invalid(format!("muon state safetensors deserialize: {e}")))?;
        self.momentum.clear();
        self.master_weights.clear();
        self.momentum_3d.clear();
        self.master_weights_3d.clear();
        for (id, name, rank) in specs {
            if *rank == 2 {
                let m_key = format!("m.{name}");
                if st.tensor(&m_key).is_ok() {
                    let (shape, vals) = read_st_f32(&st, &m_key)?;
                    if shape.len() != 2 {
                        return Err(TrainError::Invalid(format!(
                            "muon momentum '{m_key}' expected 2D, got {shape:?}"
                        )));
                    }
                    let t = Tensor::<B, 2>::from_data(
                        TensorData::new(vals, [shape[0], shape[1]]),
                        (device, burn::tensor::DType::F32),
                    );
                    self.momentum.insert(*id, t);
                }
                let w_key = format!("w.{name}");
                if st.tensor(&w_key).is_ok() {
                    let (shape, vals) = read_st_f32(&st, &w_key)?;
                    if shape.len() != 2 {
                        return Err(TrainError::Invalid(format!(
                            "muon master '{w_key}' expected 2D, got {shape:?}"
                        )));
                    }
                    let t = Tensor::<B, 2>::from_data(
                        TensorData::new(vals, [shape[0], shape[1]]),
                        (device, burn::tensor::DType::F32),
                    );
                    self.master_weights.insert(*id, t);
                }
            } else if *rank == 3 {
                let m_key = format!("m.{name}");
                if st.tensor(&m_key).is_ok() {
                    let (shape, vals) = read_st_f32(&st, &m_key)?;
                    if shape.len() != 3 {
                        return Err(TrainError::Invalid(format!(
                            "muon momentum '{m_key}' expected 3D, got {shape:?}"
                        )));
                    }
                    let t = Tensor::<B, 3>::from_data(
                        TensorData::new(vals, [shape[0], shape[1], shape[2]]),
                        (device, burn::tensor::DType::F32),
                    );
                    self.momentum_3d.insert(*id, t);
                }
                let w_key = format!("w.{name}");
                if st.tensor(&w_key).is_ok() {
                    let (shape, vals) = read_st_f32(&st, &w_key)?;
                    if shape.len() != 3 {
                        return Err(TrainError::Invalid(format!(
                            "muon master '{w_key}' expected 3D, got {shape:?}"
                        )));
                    }
                    let t = Tensor::<B, 3>::from_data(
                        TensorData::new(vals, [shape[0], shape[1], shape[2]]),
                        (device, burn::tensor::DType::F32),
                    );
                    self.master_weights_3d.insert(*id, t);
                }
            }
        }
        Ok(())
    }
}

/// Decay curve shape for [`WsdSchedule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecayShape {
    Linear,
    Sqrt,
    Cosine,
}

/// Warmup-Stable-Decay (WSD) schedule matching `src/train/schedule.py`.
#[derive(Debug, Clone, Copy)]
pub struct WsdSchedule {
    pub base_lr: f64,
    pub min_lr: f64,
    pub warmup_steps: usize,
    pub total_steps: usize,
    pub decay_frac: f64,
    pub decay_shape: DecayShape,
}

impl WsdSchedule {
    pub fn new(
        base_lr: f64,
        min_lr: f64,
        warmup_steps: usize,
        total_steps: usize,
        decay_frac: f64,
        decay_shape: DecayShape,
    ) -> Self {
        Self {
            base_lr,
            min_lr,
            warmup_steps,
            total_steps: total_steps.max(1),
            decay_frac: decay_frac.clamp(0.0, 1.0),
            decay_shape,
        }
    }

    pub fn decay_start_step(&self) -> usize {
        let decay_steps = (self.total_steps as f64 * self.decay_frac).round() as usize;
        self.total_steps.saturating_sub(decay_steps)
    }

    pub fn in_decay(&self, step: usize) -> bool {
        step >= self.decay_start_step()
    }

    pub fn lr_at(&self, step: usize) -> f64 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.base_lr * ((step + 1) as f64 / self.warmup_steps as f64);
        }
        let decay_start = self.decay_start_step();
        if step < decay_start {
            return self.base_lr;
        }
        let decay_len = self.total_steps.saturating_sub(decay_start).max(1);
        let t = ((step - decay_start) as f64 / decay_len as f64).clamp(0.0, 1.0);
        let factor = match self.decay_shape {
            DecayShape::Linear => 1.0 - t,
            DecayShape::Sqrt => 1.0 - t.sqrt(),
            DecayShape::Cosine => 0.5 * (1.0 + (std::f64::consts::PI * t).cos()),
        };
        self.min_lr + (self.base_lr - self.min_lr) * factor
    }
}

/// Loss-Free / ID Balancing mode matching `src/train/moe_balance.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BalanceMode {
    Sign,
    Id,
}

/// Auxiliary-loss-free router bias balancer (DeepSeek-V3 / ID Balancing).
#[derive(Debug, Clone)]
pub struct MoEBalancer {
    pub n_experts: usize,
    pub rate: f32,
    pub anneal_frac: f32,
    pub mode: BalanceMode,
    pub frozen: bool,
    biases: Vec<f32>,
    prev_err: Vec<f32>,
    last_load_cv: Option<f64>,
}

impl MoEBalancer {
    pub fn new(n_experts: usize, rate: f32, anneal_frac: f32, mode: BalanceMode) -> Self {
        Self {
            n_experts,
            rate,
            anneal_frac,
            mode,
            frozen: false,
            biases: vec![0.0; n_experts],
            prev_err: vec![0.0; n_experts],
            last_load_cv: None,
        }
    }

    pub fn biases(&self) -> &[f32] {
        &self.biases
    }

    pub fn last_load_cv(&self) -> Option<f64> {
        self.last_load_cv
    }

    pub fn set_biases(&mut self, biases: Vec<f32>) {
        if biases.len() == self.n_experts {
            self.biases = biases;
        }
    }

    pub fn prev_err(&self) -> &[f32] {
        &self.prev_err
    }

    pub fn set_prev_err(&mut self, prev_err: Vec<f32>) {
        if prev_err.len() == self.n_experts {
            self.prev_err = prev_err;
        }
    }

    /// Update router biases from per-expert token load counts (`progress` in `[0, 1]`).
    pub fn update(&mut self, loads: &[f32], progress: f32) -> &[f32] {
        if self.frozen || self.n_experts == 0 || loads.len() != self.n_experts {
            return &self.biases;
        }
        let gamma = if self.anneal_frac > 0.0 && progress > (1.0 - self.anneal_frac) {
            let rem = ((1.0 - progress) / self.anneal_frac).clamp(0.0, 1.0);
            self.rate * rem
        } else {
            self.rate
        };
        let total: f32 = loads.iter().sum();
        if total <= 0.0 {
            return &self.biases;
        }
        let target = total / self.n_experts as f32;
        let mean_f64 = target as f64;
        let var_f64 = loads
            .iter()
            .map(|&l| {
                let d = l as f64 - mean_f64;
                d * d
            })
            .sum::<f64>()
            / self.n_experts as f64;
        self.last_load_cv = Some(var_f64.sqrt() / mean_f64.max(1e-12));
        let sign_zero = |x: f32| -> f32 {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        };
        for (i, &load) in loads.iter().enumerate() {
            let err = target - load; // positive => underloaded => increase bias
            let delta = match self.mode {
                BalanceMode::Sign => gamma * sign_zero(err),
                BalanceMode::Id => {
                    let deriv = err - self.prev_err[i];
                    // Suppress derivative kick on zero-crossing
                    let d_term = if err * self.prev_err[i] < 0.0 {
                        0.0
                    } else {
                        0.2 * sign_zero(deriv)
                    };
                    gamma * (sign_zero(err) + d_term)
                }
            };
            self.biases[i] += delta;
            self.prev_err[i] = err;
        }
        &self.biases
    }
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use burn::backend::NdArray;
    use burn::tensor::TensorData;

    use super::*;

    type CpuB = NdArray<f32>;

    #[test]
    fn is_muon_param_matches_gorgon_010_contract() {
        // Included in Muon
        assert!(is_muon_param("layers.0.mixer.out_proj.weight", 2));
        assert!(is_muon_param("layers.6.mixer.q_proj.weight", 2));
        assert!(is_muon_param("layers.0.moe.experts.w_gate_up", 3));
        assert!(is_muon_param("layers.0.moe.experts.w_down", 3));
        assert!(is_muon_param("engram_blocks.0.w_k.weight", 2));

        // Excluded from Muon (stay on AdamW)
        assert!(!is_muon_param("layers.0.mixer.in_proj.weight", 2));
        assert!(!is_muon_param("layers.0.mixer.ssm.x_proj.weight", 2));
        assert!(!is_muon_param("layers.0.mixer.ssm.dt_proj.weight", 2));
        assert!(!is_muon_param("layers.0.moe.router.weight", 2));
        assert!(!is_muon_param("embedding.weight", 2));
        assert!(!is_muon_param("lm_head.weight", 2));
        assert!(!is_muon_param("attn_res.queries.0", 2));
        assert!(!is_muon_param("engram_blocks.0.engram_tables.0.weight", 2));
        assert!(!is_muon_param("layers.0.mixer.conv.weight", 3));
        assert!(!is_muon_param("layers.0.mixer.norm.weight", 1));
    }

    #[test]
    fn polar_express_orthogonalizes_matrix() {
        let dev = Default::default();
        // Well-conditioned full-rank 8x8 matrix (diag 2.0 + deterministic off-diag perturbation)
        let mut data = vec![0.0f32; 64];
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for r in 0..8 {
            for c in 0..8 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let v = ((state >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
                data[r * 8 + c] = v * 0.4 + if r == c { 2.0 } else { 0.0 };
            }
        }
        let g = Tensor::<CpuB, 2>::from_data(TensorData::new(data, [8, 8]), &dev);
        let eye = Tensor::<CpuB, 2>::eye(8, &dev);
        let raw_err = (g.clone().transpose().matmul(g.clone()) - eye.clone())
            .powf_scalar(2.0)
            .sum()
            .sqrt()
            .into_data()
            .to_vec::<f32>()
            .unwrap()[0];
        let u = polar_express_ns5(g, 5);
        let err = (u.clone().transpose().matmul(u) - eye)
            .powf_scalar(2.0)
            .sum()
            .sqrt()
            .into_data()
            .to_vec::<f32>()
            .unwrap()[0];
        assert!(
            err < 1.0 && err < raw_err * 0.1,
            "expected orthogonalization contraction: raw_err={raw_err}, err={err}"
        );
    }

    #[test]
    fn wsd_schedule_and_moe_balancer_behavior() {
        let wsd = WsdSchedule::new(1e-3, 0.0, 10, 100, 0.10, DecayShape::Linear);
        assert!((wsd.lr_at(0) - 1e-4).abs() < 1e-9);
        assert!((wsd.lr_at(50) - 1e-3).abs() < 1e-9);
        assert!(!wsd.in_decay(89));
        assert!(wsd.in_decay(90));
        assert!((wsd.lr_at(95) - 5e-4).abs() < 1e-9);

        // Balanced experts (err == 0.0) must NOT drift positively
        let mut bal_zero = MoEBalancer::new(4, 0.01, 0.0, BalanceMode::Id);
        for _ in 0..5 {
            bal_zero.update(&[10.0, 10.0, 10.0, 10.0], 0.5);
        }
        assert!(
            bal_zero.biases().iter().all(|&b| b.abs() < 1e-9),
            "balanced experts must remain at 0.0 bias, got {:?}",
            bal_zero.biases()
        );

        let mut bal = MoEBalancer::new(4, 0.01, 0.04, BalanceMode::Id);
        bal.update(&[100.0, 10.0, 10.0, 10.0], 0.5);
        assert!(bal.biases()[0] < 0.0);
        assert!(bal.biases()[1] > 0.0);
    }
}

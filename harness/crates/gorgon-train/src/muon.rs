//! Gorgon `0.1.0` optimizer & balancing primitives:
//! - Exact `is_muon_param` partition matching `src/model/blocks.py:1169-1192`
//! - 5-step quintic Polar Express / Newton-Schulz orthogonalization (`cuda_muon.py`)
//! - `WsdSchedule` (Warmup-Stable-Decay with linear/sqrt/cosine decay)
//! - Loss-Free / ID `MoEBalancer` (`src/train/moe_balance.py`)

use std::collections::HashMap;

use burn::module::ParamId;
use burn::prelude::*;
use burn::tensor::FloatDType;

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

/// 5-step quintic Newton-Schulz / Polar Express orthogonalization of a 2D gradient/momentum matrix.
pub fn polar_express_ns5<B: Backend>(g: Tensor<B, 2>, steps: usize) -> Tensor<B, 2> {
    const A: f32 = 3.4445;
    const B_COEFF: f32 = -4.7750;
    const C: f32 = 2.0315;

    let [rows, cols] = g.dims();
    let transposed = rows > cols;
    let mut x = if transposed { g.transpose() } else { g };

    let norm = x.clone().powf_scalar(2.0).sum().sqrt() + 1e-7;
    x = x / norm.unsqueeze_dim::<2>(0);

    for _ in 0..steps.max(1) {
        let a_mat = x.clone().matmul(x.clone().transpose()); // (r, r)
        let a2 = a_mat.clone().matmul(a_mat.clone());
        let b_mat = a_mat * B_COEFF + a2 * C;
        x = x.clone() * A + b_mat.matmul(x);
    }

    if transposed {
        x.transpose()
    } else {
        x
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
}

impl<B: Backend> MuonGroup<B> {
    pub fn new(config: MuonConfig) -> Self {
        Self {
            config,
            momentum: HashMap::new(),
            master_weights: HashMap::new(),
        }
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
        for (i, &load) in loads.iter().enumerate() {
            let err = target - load; // positive => underloaded => increase bias
            let delta = match self.mode {
                BalanceMode::Sign => gamma * err.signum(),
                BalanceMode::Id => {
                    let deriv = err - self.prev_err[i];
                    // Suppress derivative kick on zero-crossing
                    let d_term = if err * self.prev_err[i] < 0.0 {
                        0.0
                    } else {
                        0.2 * deriv.signum()
                    };
                    gamma * (err.signum() + d_term)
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

        let mut bal = MoEBalancer::new(4, 0.01, 0.04, BalanceMode::Id);
        bal.update(&[100.0, 10.0, 10.0, 10.0], 0.5);
        assert!(bal.biases()[0] < 0.0);
        assert!(bal.biases()[1] > 0.0);
    }
}

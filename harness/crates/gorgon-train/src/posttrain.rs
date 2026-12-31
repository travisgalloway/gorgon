//! Post-training objectives and step runners: SFT, Contrastive SFT, DPO, GRPO/GSPO, and SDPO.
//!
//! Mirrors `src/model/cuda_train_step.py` (`make_sft_train_step`,
//! `make_contrastive_sft_train_step`, `make_dpo_train_step`, `make_grpo_train_step`,
//! `make_sdpo_train_step`) while preserving the hard boundary that `src/lsp/`
//! (`tsserver`, `tsc`, `prettier`, `opengrep`) runs strictly in Python/Linux RLVR
//! and writes JSONL rollout batches consumed by `gorgon-train posttrain --mode grpo`.

use std::fs;
use std::path::Path;

use burn::module::ParamId;
use burn::optim::{GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::activation::log_softmax;
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{DType, FloatDType, Int, TensorData};
use serde::{Deserialize, Serialize};

use crate::hybrid::ActiveModel;
use crate::kernels::GorgonKernelBackend;
use crate::optim::clip_global_grad_norm_device;
use crate::{Result, TrainError};

/// Masked token batch `(inputs, targets, mask)` of shape `[batch_size, seq_len]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaskedSeqBatch {
    pub batch_size: usize,
    pub seq_len: usize,
    pub inputs: Vec<i64>,
    pub targets: Vec<i64>,
    pub mask: Vec<f32>,
}

impl MaskedSeqBatch {
    /// Construct from `(inputs, targets)` where prompt/ignored positions have `target == -100`.
    pub fn from_ignore_index(
        batch_size: usize,
        seq_len: usize,
        inputs: Vec<i64>,
        targets: Vec<i64>,
    ) -> Self {
        let mut safe_targets = Vec::with_capacity(targets.len());
        let mut mask = Vec::with_capacity(targets.len());
        for t in targets {
            if t < 0 {
                safe_targets.push(0);
                mask.push(0.0);
            } else {
                safe_targets.push(t);
                mask.push(1.0);
            }
        }
        Self {
            batch_size,
            seq_len,
            inputs,
            targets: safe_targets,
            mask,
        }
    }
}

/// Contrastive SFT microbatch pairing a positive and negative masked sequence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContrastiveSftBatch {
    pub pos: MaskedSeqBatch,
    pub neg: MaskedSeqBatch,
}

/// DPO preference microbatch pairing chosen and rejected sequences with optional
/// precomputed reference log-probs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DpoBatch {
    pub chosen: MaskedSeqBatch,
    pub rejected: MaskedSeqBatch,
    #[serde(default)]
    pub ref_chosen_logp: Option<Vec<f32>>,
    #[serde(default)]
    pub ref_rejected_logp: Option<Vec<f32>>,
}

/// GRPO / GSPO rollout microbatch produced by Python RLVR (`src/lsp/` scoring).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrpoBatch {
    pub seq: MaskedSeqBatch,
    pub advantages: Vec<f32>,
    #[serde(default)]
    pub ref_logp: Option<Vec<f32>>,
    #[serde(default)]
    pub old_logp: Option<Vec<f32>>,
}

/// Raw JSONL RLVR group record `(prompt, completions[], rewards[])` exported by Python RLVR.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrpoRolloutGroup {
    pub prompt: Vec<i64>,
    pub completions: Vec<Vec<i64>>,
    pub rewards: Vec<f32>,
    #[serde(default)]
    pub ref_logp: Option<Vec<f32>>,
    #[serde(default)]
    pub old_logp: Option<Vec<f32>>,
}

impl MaskedSeqBatch {
    pub fn validate(&self) -> Result<()> {
        if self.batch_size == 0 || self.seq_len == 0 {
            return Err(TrainError::Invalid(format!(
                "MaskedSeqBatch requires batch_size > 0 and seq_len > 0, got ({}, {})",
                self.batch_size, self.seq_len
            )));
        }
        let expected = self.batch_size * self.seq_len;
        if self.inputs.len() != expected
            || self.targets.len() != expected
            || self.mask.len() != expected
        {
            return Err(TrainError::Invalid(format!(
                "MaskedSeqBatch length mismatch: expected {expected} (B={} * L={}), got inputs={}, targets={}, mask={}",
                self.batch_size,
                self.seq_len,
                self.inputs.len(),
                self.targets.len(),
                self.mask.len()
            )));
        }
        Ok(())
    }
}

impl ContrastiveSftBatch {
    pub fn validate(&self) -> Result<()> {
        self.pos.validate()?;
        self.neg.validate()?;
        if self.pos.batch_size != self.neg.batch_size {
            return Err(TrainError::Invalid(format!(
                "ContrastiveSftBatch pos.batch_size ({}) != neg.batch_size ({})",
                self.pos.batch_size, self.neg.batch_size
            )));
        }
        Ok(())
    }
}

impl DpoBatch {
    pub fn validate(&self) -> Result<()> {
        self.chosen.validate()?;
        self.rejected.validate()?;
        let b = self.chosen.batch_size;
        if self.rejected.batch_size != b {
            return Err(TrainError::Invalid(format!(
                "DpoBatch chosen.batch_size ({b}) != rejected.batch_size ({})",
                self.rejected.batch_size
            )));
        }
        if let Some(ref rc) = self.ref_chosen_logp {
            if rc.len() != b {
                return Err(TrainError::Invalid(format!(
                    "DpoBatch ref_chosen_logp len ({}) != batch_size ({b})",
                    rc.len()
                )));
            }
        }
        if let Some(ref rr) = self.ref_rejected_logp {
            if rr.len() != b {
                return Err(TrainError::Invalid(format!(
                    "DpoBatch ref_rejected_logp len ({}) != batch_size ({b})",
                    rr.len()
                )));
            }
        }
        Ok(())
    }
}

impl GrpoBatch {
    pub fn validate(&self) -> Result<()> {
        self.seq.validate()?;
        let b = self.seq.batch_size;
        if self.advantages.len() != b {
            return Err(TrainError::Invalid(format!(
                "GrpoBatch advantages len ({}) != batch_size ({b})",
                self.advantages.len()
            )));
        }
        if let Some(ref rlp) = self.ref_logp {
            if rlp.len() != b {
                return Err(TrainError::Invalid(format!(
                    "GrpoBatch ref_logp len ({}) != batch_size ({b})",
                    rlp.len()
                )));
            }
        }
        if let Some(ref olp) = self.old_logp {
            if olp.len() != b {
                return Err(TrainError::Invalid(format!(
                    "GrpoBatch old_logp len ({}) != batch_size ({b})",
                    olp.len()
                )));
            }
        }
        Ok(())
    }
}

impl GrpoRolloutGroup {
    /// Convert a `(prompt, completions[], rewards[])` group into a padded `GrpoBatch`
    /// with group-normalized advantages `(r_i - mean(r)) / (std(r) + 1e-8)`.
    pub fn into_batch(&self, pad_token: i64) -> Result<GrpoBatch> {
        let g = self.completions.len();
        if g == 0 || g != self.rewards.len() {
            return Err(TrainError::Invalid(format!(
                "invalid GRPO rollout group: completions={g}, rewards={}",
                self.rewards.len()
            )));
        }
        if let Some(ref rlp) = self.ref_logp {
            if rlp.len() != g {
                return Err(TrainError::Invalid(format!(
                    "invalid GRPO rollout group: ref_logp len ({}) != completions ({g})",
                    rlp.len()
                )));
            }
        }
        if let Some(ref olp) = self.old_logp {
            if olp.len() != g {
                return Err(TrainError::Invalid(format!(
                    "invalid GRPO rollout group: old_logp len ({}) != completions ({g})",
                    olp.len()
                )));
            }
        }
        let prompt_len = self.prompt.len();
        let max_full = self
            .completions
            .iter()
            .map(|c| prompt_len + c.len())
            .max()
            .unwrap_or(0);
        if max_full < 2 {
            return Err(TrainError::Invalid(
                "GRPO rollout sequence length must be >= 2".into(),
            ));
        }
        let seq_len = max_full - 1;
        let mut inputs = vec![pad_token; g * seq_len];
        let mut targets = vec![0i64; g * seq_len];
        let mut mask = vec![0.0f32; g * seq_len];

        for (i, comp) in self.completions.iter().enumerate() {
            let mut full = Vec::with_capacity(prompt_len + comp.len());
            full.extend_from_slice(&self.prompt);
            full.extend_from_slice(comp);
            let valid_pairs = full.len().saturating_sub(1).min(seq_len);
            let base = i * seq_len;
            for t in 0..valid_pairs {
                inputs[base + t] = full[t];
                targets[base + t] = full[t + 1];
                // Loss mask applies strictly to completion tokens (t + 1 >= prompt_len)
                if t + 1 >= prompt_len {
                    mask[base + t] = 1.0;
                }
            }
        }

        let mean = self.rewards.iter().copied().sum::<f32>() / g as f32;
        let var = self
            .rewards
            .iter()
            .map(|&r| {
                let d = r - mean;
                d * d
            })
            .sum::<f32>()
            / g as f32;
        let std = var.sqrt();
        let advantages: Vec<f32> = self
            .rewards
            .iter()
            .map(|&r| (r - mean) / (std + 1e-8))
            .collect();

        Ok(GrpoBatch {
            seq: MaskedSeqBatch {
                batch_size: g,
                seq_len,
                inputs,
                targets,
                mask,
            },
            advantages,
            ref_logp: self.ref_logp.clone(),
            old_logp: self.old_logp.clone(),
        })
    }
}

/// GRPO / GSPO hyperparameters matching `make_grpo_train_step`.
#[derive(Debug, Clone, Copy)]
pub struct GrpoConfig {
    pub beta: f64,
    pub use_gspo: bool,
    pub eps_low: f64,
    pub eps_high: f64,
}

impl Default for GrpoConfig {
    fn default() -> Self {
        Self {
            beta: 0.04,
            use_gspo: false,
            eps_low: 3e-4,
            eps_high: 4e-4,
        }
    }
}

/// SDPO / GKD divergence mode matching `make_sdpo_train_step`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdpoKlMode {
    ReverseKl,
    ForwardKl,
    Jsd,
}

/// SDPO / GKD hyperparameters matching `make_sdpo_train_step`.
#[derive(Debug, Clone, Copy)]
pub struct SdpoConfig {
    pub kl_mode: SdpoKlMode,
    pub temperature: f64,
    pub jsd_beta: f64,
    pub ce_weight: f64,
}

impl Default for SdpoConfig {
    fn default() -> Self {
        Self {
            kl_mode: SdpoKlMode::ReverseKl,
            temperature: 1.0,
            jsd_beta: 0.5,
            ce_weight: 0.0,
        }
    }
}

/// Per-sequence SUMMED log-prob of `targets` over masked response positions: `(B,)`.
/// Matches `src/model/cuda_train_step.py::_masked_seq_logprob` in fp32.
pub fn masked_seq_logprob<B: Backend + GorgonKernelBackend>(
    model: &ActiveModel<B>,
    batch: &MaskedSeqBatch,
    route_biases: &[Vec<f32>],
    device: &B::Device,
) -> Tensor<B, 1> {
    let b = batch.batch_size;
    let l = batch.seq_len;
    let (logits, _) = model.forward_logits_device(&batch.inputs, b, l, None, route_biases, device);
    let log_probs = log_softmax(logits.cast(FloatDType::F32), 2); // (B, L, V)
    let safe_t: Vec<i64> = batch.targets.iter().map(|&t| t.max(0)).collect();
    let idx = Tensor::<B, 3, Int>::from_data(TensorData::new(safe_t, [b, l, 1]), device);
    let chosen = log_probs.gather(2, idx).reshape([b, l]);
    let mask = Tensor::<B, 2>::from_data(
        TensorData::new(batch.mask.clone(), [b, l]),
        (device, DType::F32),
    );
    (chosen * mask).sum_dim(1).reshape([b])
}

/// Masked token-level SFT cross-entropy loss in fp32.
pub fn masked_sft_loss<B: Backend + GorgonKernelBackend>(
    model: &ActiveModel<B>,
    batch: &MaskedSeqBatch,
    route_biases: &[Vec<f32>],
    device: &B::Device,
) -> Tensor<B, 1> {
    let b = batch.batch_size;
    let l = batch.seq_len;
    let n = b * l;
    let (logits, _) = model.forward_logits_device(&batch.inputs, b, l, None, route_biases, device);
    let [_, _, v] = logits.dims();
    let log_probs = log_softmax(logits.reshape([n, v]).cast(FloatDType::F32), 1);
    let safe_t: Vec<i64> = batch.targets.iter().map(|&t| t.max(0)).collect();
    let idx = Tensor::<B, 2, Int>::from_data(TensorData::new(safe_t, [n, 1]), device);
    let nll = log_probs.gather(1, idx).reshape([n]).neg();
    let mask = Tensor::<B, 1>::from_data(
        TensorData::new(batch.mask.clone(), [n]),
        (device, DType::F32),
    );
    let denom = mask.clone().sum().clamp_min(1.0);
    (nll * mask).sum() / denom
}

/// Contrastive SFT loss: `sft_loss(pos) + aux_weight * mean(clamp_min(margin - (lp_pos - lp_neg), 0))`.
/// Shares a single forward pass over `batch.pos` for both the SFT NLL and `lp_pos`.
pub fn contrastive_sft_loss<B: Backend + GorgonKernelBackend>(
    model: &ActiveModel<B>,
    batch: &ContrastiveSftBatch,
    margin: f64,
    aux_weight: f64,
    route_biases: &[Vec<f32>],
    device: &B::Device,
) -> Tensor<B, 1> {
    let b = batch.pos.batch_size;
    let l = batch.pos.seq_len;
    let (logits_raw, _) =
        model.forward_logits_device(&batch.pos.inputs, b, l, None, route_biases, device);
    let log_probs = log_softmax(logits_raw.cast(FloatDType::F32), 2);
    let [_, _, v] = log_probs.dims();
    let idx = Tensor::<B, 2, Int>::from_data(
        TensorData::new(batch.pos.targets.clone(), [b * l, 1]),
        device,
    );
    let chosen_lp = log_probs.reshape([b * l, v]).gather(1, idx).reshape([b, l]);
    let mask = Tensor::<B, 2>::from_data(
        TensorData::new(batch.pos.mask.clone(), [b, l]),
        (device, DType::F32),
    );
    let denom = mask.clone().sum().clamp_min(1.0);
    let sft = (chosen_lp.clone().neg() * mask.clone()).sum() / denom;
    if aux_weight <= 0.0 {
        return sft;
    }
    let lp_pos = (chosen_lp * mask).sum_dim(1).reshape([b]);
    let lp_neg = masked_seq_logprob(model, &batch.neg, route_biases, device);
    let m_loss = ((lp_pos - lp_neg).neg() + margin).clamp_min(0.0).mean();
    sft + m_loss * aux_weight
}

/// Smooth, overflow-safe `-log_sigmoid(x) = softplus(-x)` with exact derivative `-0.5` at `x == 0.0`
/// (switches to linear `-x` only for `-x > 20.0`, avoiding any kink at `x == 0.0`).
fn neg_log_sigmoid<B: Backend>(x: Tensor<B, 1>) -> Tensor<B, 1> {
    let neg_x = x.neg();
    let big = neg_x.clone().greater_elem(20.0);
    let safe = neg_x.clone().clamp_max(20.0);
    let sp = (safe.exp() + 1.0).log();
    sp.mask_where(big, neg_x)
}

/// DPO preference loss: `-mean(log_sigmoid(beta * ((pi_w - ref_w) - (pi_l - ref_l))))`.
pub fn dpo_loss<B: Backend + GorgonKernelBackend>(
    policy: &ActiveModel<B>,
    ref_model: Option<&ActiveModel<B>>,
    batch: &DpoBatch,
    beta: f64,
    route_biases: &[Vec<f32>],
    device: &B::Device,
) -> Result<Tensor<B, 1>> {
    let lp_c = masked_seq_logprob(policy, &batch.chosen, route_biases, device);
    let lp_r = masked_seq_logprob(policy, &batch.rejected, route_biases, device);
    let b = batch.chosen.batch_size;

    let (lr_c, lr_r) = match (&batch.ref_chosen_logp, &batch.ref_rejected_logp) {
        (Some(rc), Some(rr)) => (
            Tensor::<B, 1>::from_data(TensorData::new(rc.clone(), [b]), (device, DType::F32)),
            Tensor::<B, 1>::from_data(TensorData::new(rr.clone(), [b]), (device, DType::F32)),
        ),
        _ => {
            let rm = ref_model.ok_or_else(|| {
                TrainError::Invalid(
                    "DPO requires either a reference model or precomputed ref_*_logp".into(),
                )
            })?;
            (
                masked_seq_logprob(rm, &batch.chosen, &[], device).detach(),
                masked_seq_logprob(rm, &batch.rejected, &[], device).detach(),
            )
        }
    };

    let margin = ((lp_c - lr_c) - (lp_r - lr_r)) * beta;
    Ok(neg_log_sigmoid(margin).mean())
}

/// GRPO / GSPO policy gradient loss with optional Schulman KL penalty.
pub fn grpo_loss<B: Backend + GorgonKernelBackend>(
    model: &ActiveModel<B>,
    batch: &GrpoBatch,
    cfg: GrpoConfig,
    route_biases: &[Vec<f32>],
    device: &B::Device,
) -> Tensor<B, 1> {
    let b = batch.seq.batch_size;
    let l = batch.seq.seq_len;
    let logp = masked_seq_logprob(model, &batch.seq, route_biases, device);
    let adv = Tensor::<B, 1>::from_data(
        TensorData::new(batch.advantages.clone(), [b]),
        (device, DType::F32),
    );

    let mut loss = if cfg.use_gspo {
        let mask = Tensor::<B, 2>::from_data(
            TensorData::new(batch.seq.mask.clone(), [b, l]),
            (device, DType::F32),
        );
        let seq_lens = mask.sum_dim(1).reshape([b]).clamp_min(1.0);
        let old_lp = match &batch.old_logp {
            Some(old) => {
                Tensor::<B, 1>::from_data(TensorData::new(old.clone(), [b]), (device, DType::F32))
            }
            None => logp.clone().detach(),
        };
        let log_ratio = ((logp.clone() - old_lp) / seq_lens).clamp(-20.0, 20.0);
        let ratio = log_ratio.exp();
        let clipped = ratio.clone().clamp(1.0 - cfg.eps_low, 1.0 + cfg.eps_high);
        let surr_unclipped = ratio * adv.clone();
        let surr_clipped = clipped * adv;
        // elementwise min(a, b) = a - clamp_min(a - b, 0)
        let surr = surr_unclipped.clone() - (surr_unclipped - surr_clipped).clamp_min(0.0);
        surr.mean().neg()
    } else {
        (adv * logp.clone()).mean().neg()
    };

    if cfg.beta > 0.0 {
        if let Some(ref rlp) = batch.ref_logp {
            let ref_lp =
                Tensor::<B, 1>::from_data(TensorData::new(rlp.clone(), [b]), (device, DType::F32));
            let diff = ref_lp - logp;
            let kl = diff.clone().clamp(-50.0, 50.0).exp() - diff - 1.0;
            loss = loss + kl.mean() * cfg.beta;
        }
    }
    loss
}

/// SDPO / GKD on-policy self-distillation loss from a frozen teacher model into student.
pub fn sdpo_loss<B: Backend + GorgonKernelBackend>(
    student: &ActiveModel<B>,
    teacher: &ActiveModel<B>,
    batch: &MaskedSeqBatch,
    cfg: SdpoConfig,
    route_biases: &[Vec<f32>],
    device: &B::Device,
) -> Tensor<B, 1> {
    let b = batch.batch_size;
    let l = batch.seq_len;
    let (s_logits_raw, _) =
        student.forward_logits_device(&batch.inputs, b, l, None, route_biases, device);
    let (t_logits_raw, _) = teacher.forward_logits_device(&batch.inputs, b, l, None, &[], device);
    let s_logits = s_logits_raw.cast(FloatDType::F32);
    let t_logits = t_logits_raw.cast(FloatDType::F32).detach();

    let temp = cfg.temperature.max(1e-6);
    let inv_t = 1.0 / temp;
    let t_sq = temp * temp;
    let log_p_s = log_softmax(s_logits.clone() * inv_t, 2);
    let log_p_t = log_softmax(t_logits * inv_t, 2);
    let p_s = log_p_s.clone().exp();
    let p_t = log_p_t.clone().exp();

    let tok_div = match cfg.kl_mode {
        SdpoKlMode::ReverseKl => (p_s * (log_p_s - log_p_t)).sum_dim(2).reshape([b, l]),
        SdpoKlMode::ForwardKl => (p_t * (log_p_t - log_p_s)).sum_dim(2).reshape([b, l]),
        SdpoKlMode::Jsd => {
            let mix =
                (p_t.clone() * cfg.jsd_beta + p_s.clone() * (1.0 - cfg.jsd_beta)).clamp_min(1e-12);
            let log_mix = mix.log();
            let kl_t = (p_t * (log_p_t - log_mix.clone()))
                .sum_dim(2)
                .reshape([b, l]);
            let kl_s = (p_s * (log_p_s - log_mix)).sum_dim(2).reshape([b, l]);
            kl_t * cfg.jsd_beta + kl_s * (1.0 - cfg.jsd_beta)
        }
    };

    let mask = Tensor::<B, 2>::from_data(
        TensorData::new(batch.mask.clone(), [b, l]),
        (device, DType::F32),
    );
    let denom = mask.clone().sum().clamp_min(1.0);
    let mut loss = (tok_div * mask.clone()).sum() / denom.clone() * t_sq;

    if cfg.ce_weight > 0.0 {
        let [_, _, v] = s_logits.dims();
        let n = b * l;
        let lp = log_softmax(s_logits.reshape([n, v]), 1);
        let safe_t: Vec<i64> = batch.targets.iter().map(|&t| t.max(0)).collect();
        let idx = Tensor::<B, 2, Int>::from_data(TensorData::new(safe_t, [n, 1]), device);
        let nll = lp.gather(1, idx).reshape([n]).neg();
        let ce = (nll * mask.reshape([n])).sum() / denom;
        loss = loss + ce * cfg.ce_weight;
    }
    loss
}

/// Apply one optimizer step with global L2 grad-norm clipping for any post-training loss.
pub fn step_posttrain_loss<B, O>(
    model: ActiveModel<B>,
    optim: &mut O,
    loss: Tensor<B, 1>,
    lr: f64,
    grad_clip: f32,
) -> (ActiveModel<B>, f32)
where
    B: AutodiffBackend + GorgonKernelBackend,
    O: Optimizer<ActiveModel<B>, B>,
{
    let specs = model.param_specs();
    let ids: Vec<(ParamId, usize)> = specs.iter().map(|(id, _, r)| (*id, *r)).collect();
    let loss_val = loss
        .clone()
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .expect("scalar posttrain loss")[0];
    let grads = loss.backward();
    let mut grad_params = GradientsParams::from_grads(grads, &model);
    if grad_clip > 0.0 {
        clip_global_grad_norm_device::<B>(&ids, &mut grad_params, grad_clip);
    }
    let next_model = optim.step(lr, model, grad_params);
    (next_model, loss_val)
}

/// Load a JSONL file of `T` records (one JSON object per non-empty line).
pub fn load_jsonl_records<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>> {
    let raw = fs::read_to_string(path)?;
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: T = serde_json::from_str(trimmed).map_err(|e| {
            TrainError::Invalid(format!(
                "invalid JSONL record at {}:{}: {e}",
                path.display(),
                idx + 1
            ))
        })?;
        out.push(rec);
    }
    if out.is_empty() {
        return Err(TrainError::Invalid(format!(
            "JSONL file {} contains no records",
            path.display()
        )));
    }
    Ok(out)
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use burn::backend::{Autodiff, NdArray};
    use tempfile::tempdir;

    use super::*;
    use crate::conformance::toy_test_config;
    use crate::optim::build_fp32_master_adamw;

    type CpuAd = Autodiff<NdArray<f32>>;

    fn small_mamba_cfg() -> gorgon_config::ModelConfig {
        let mut cfg = toy_test_config();
        cfg.d_model = 32;
        cfg.n_layers = 2;
        cfg.head_dim = 16;
        cfg.d_state = 8;
        cfg.vocab_size = 64;
        cfg.seq_len = 16;
        cfg.chunk_size = Some(8);
        cfg.validate().unwrap();
        cfg
    }

    #[test]
    fn posttrain_sft_contrastive_dpo_grpo_sdpo_steps_and_rollout_loader() {
        let cfg = small_mamba_cfg();
        let dev = Default::default();
        let mut model = ActiveModel::<CpuAd>::init(&cfg, 7, &dev);
        let ref_model = ActiveModel::<CpuAd>::init(&cfg, 7, &dev);
        let mut optim = build_fp32_master_adamw(0.01, 0.999).init();

        let pos = MaskedSeqBatch::from_ignore_index(
            2,
            8,
            (0..16).map(|i| (i * 3 + 1) % 64).collect(),
            (0..16)
                .map(|i| if i % 8 < 2 { -100 } else { (i * 3 + 2) % 64 })
                .collect(),
        );
        let neg = MaskedSeqBatch::from_ignore_index(
            2,
            8,
            (0..16).map(|i| (i * 5 + 7) % 64).collect(),
            (0..16)
                .map(|i| if i % 8 < 2 { -100 } else { (i * 5 + 9) % 64 })
                .collect(),
        );

        // 1. SFT + Contrastive SFT
        let c_loss = contrastive_sft_loss(
            &model,
            &ContrastiveSftBatch {
                pos: pos.clone(),
                neg: neg.clone(),
            },
            1.0,
            0.5,
            &[],
            &dev,
        );
        let (m1, l_c) = step_posttrain_loss(model, &mut optim, c_loss, 3e-4, 1.0);
        assert!(l_c.is_finite() && l_c > 0.0);
        model = m1;

        // 2. DPO
        let dpo_l = dpo_loss(
            &model,
            Some(&ref_model),
            &DpoBatch {
                chosen: pos.clone(),
                rejected: neg,
                ref_chosen_logp: None,
                ref_rejected_logp: None,
            },
            0.1,
            &[],
            &dev,
        )
        .unwrap();
        let (m2, l_dpo) = step_posttrain_loss(model, &mut optim, dpo_l, 3e-4, 1.0);
        assert!(l_dpo.is_finite() && l_dpo > 0.0);
        model = m2;

        // 3. GRPO rollout JSONL group -> GSPO + Schulman KL step
        let group = GrpoRolloutGroup {
            prompt: vec![1, 2, 3],
            completions: vec![vec![4, 5, 6, 7], vec![8, 9, 10]],
            rewards: vec![1.0, 0.0],
            ref_logp: Some(vec![-10.0, -10.5]),
            old_logp: Some(vec![-9.8, -10.4]),
        };
        let grpo_b = group.into_batch(0).unwrap();
        assert_eq!(grpo_b.seq.batch_size, 2);
        assert_eq!(grpo_b.seq.seq_len, 6);
        assert!((grpo_b.advantages[0] + grpo_b.advantages[1]).abs() < 1e-5);
        let grpo_l = grpo_loss(
            &model,
            &grpo_b,
            GrpoConfig {
                beta: 0.04,
                use_gspo: true,
                eps_low: 3e-4,
                eps_high: 4e-4,
            },
            &[],
            &dev,
        );
        let (m3, l_grpo) = step_posttrain_loss(model, &mut optim, grpo_l, 3e-4, 1.0);
        assert!(l_grpo.is_finite());
        model = m3;

        // 4. SDPO reverse KL + CE
        let sdpo_l = sdpo_loss(
            &model,
            &ref_model,
            &pos,
            SdpoConfig {
                kl_mode: SdpoKlMode::ReverseKl,
                temperature: 1.0,
                jsd_beta: 0.5,
                ce_weight: 0.1,
            },
            &[],
            &dev,
        );
        let (_m4, l_sdpo) = step_posttrain_loss(model, &mut optim, sdpo_l, 3e-4, 1.0);
        assert!(l_sdpo.is_finite() && l_sdpo >= 0.0);
    }

    #[test]
    fn posttrain_python_cuda_train_step_fp32_parity() {
        use std::path::PathBuf;
        use std::process::Command;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let repo_root = manifest_dir
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .unwrap();
        let py_candidates = [
            repo_root.join(".venv/bin/python"),
            repo_root
                .parent()
                .and_then(|p| p.parent())
                .map(|p| p.join(".venv/bin/python"))
                .unwrap_or_else(|| PathBuf::from("python3")),
        ];
        let py = match py_candidates.iter().find(|p| p.exists()) {
            Some(p) => p.clone(),
            None => return,
        };
        let probe = Command::new(&py)
            .args(["-c", "import torch, safetensors"])
            .output();
        if !matches!(probe, Ok(ref o) if o.status.success()) {
            return;
        }

        let cfg = small_mamba_cfg();
        let dev = Default::default();
        let policy = ActiveModel::<CpuAd>::init(&cfg, 13, &dev);
        let ref_m = ActiveModel::<CpuAd>::init(&cfg, 29, &dev);

        let pos = MaskedSeqBatch::from_ignore_index(
            2,
            8,
            (0..16).map(|i| (i * 3 + 1) % 64).collect(),
            (0..16)
                .map(|i| if i % 8 < 2 { -100 } else { (i * 3 + 2) % 64 })
                .collect(),
        );
        let neg = MaskedSeqBatch::from_ignore_index(
            2,
            8,
            (0..16).map(|i| (i * 5 + 7) % 64).collect(),
            (0..16)
                .map(|i| if i % 8 < 2 { -100 } else { (i * 5 + 9) % 64 })
                .collect(),
        );

        let sft_t = masked_sft_loss(&policy, &pos, &[], &dev);
        let sft_v = sft_t.clone().into_data().to_vec::<f32>().unwrap()[0];
        let sft_g = sft_t.backward();
        let sft_emb_g = match &policy {
            ActiveModel::Mamba(m) => m
                .embedding
                .grad(&sft_g)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            ActiveModel::Hybrid(_) => unreachable!(),
        };

        let dpo_t = dpo_loss(
            &policy,
            Some(&ref_m),
            &DpoBatch {
                chosen: pos.clone(),
                rejected: neg.clone(),
                ref_chosen_logp: None,
                ref_rejected_logp: None,
            },
            0.1,
            &[],
            &dev,
        )
        .unwrap();
        let dpo_v = dpo_t.clone().into_data().to_vec::<f32>().unwrap()[0];
        let dpo_g = dpo_t.backward();
        let dpo_emb_g = match &policy {
            ActiveModel::Mamba(m) => m
                .embedding
                .grad(&dpo_g)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            ActiveModel::Hybrid(_) => unreachable!(),
        };

        let grpo_b = GrpoBatch {
            seq: pos.clone(),
            advantages: vec![1.0, -1.0],
            ref_logp: Some(vec![-24.0, -25.0]),
            old_logp: Some(vec![-23.8, -24.9]),
        };
        let grpo_t = grpo_loss(
            &policy,
            &grpo_b,
            GrpoConfig {
                beta: 0.04,
                use_gspo: true,
                eps_low: 3e-4,
                eps_high: 4e-4,
            },
            &[],
            &dev,
        );
        let grpo_v = grpo_t.clone().into_data().to_vec::<f32>().unwrap()[0];
        let grpo_g = grpo_t.backward();
        let grpo_emb_g = match &policy {
            ActiveModel::Mamba(m) => m
                .embedding
                .grad(&grpo_g)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            ActiveModel::Hybrid(_) => unreachable!(),
        };

        let dir = tempdir().unwrap();
        let pol_path = dir.path().join("policy.safetensors");
        let ref_path = dir.path().join("ref.safetensors");
        let json_path = dir.path().join("ref.json");
        fs::write(&pol_path, policy.to_safetensors_bytes(&[]).unwrap()).unwrap();
        fs::write(&ref_path, ref_m.to_safetensors_bytes(&[]).unwrap()).unwrap();
        fs::write(
            &json_path,
            serde_json::to_vec(&serde_json::json!({
                "pos": pos,
                "neg": neg,
                "sft_loss": sft_v,
                "sft_emb_grad": sft_emb_g,
                "dpo_loss": dpo_v,
                "dpo_emb_grad": dpo_emb_g,
                "grpo_loss": grpo_v,
                "grpo_emb_grad": grpo_emb_g,
            }))
            .unwrap(),
        )
        .unwrap();

        let script = r#"
import json, sys, numpy as np, torch, torch.nn.functional as F
from safetensors.numpy import load_file
sys.path.insert(0, sys.argv[1])
from src.model.blocks import MambaConfig
from src.model.cuda_backend import CUDAMambaModel
from src.model.cuda_train_step import _masked_seq_logprob

cfg = MambaConfig(
    d_model=32, n_layers=2, d_state=8, expand=2, d_conv=4, head_dim=16,
    vocab_size=64, seq_len=16, tie_embeddings=True, precision="fp32", chunk_size=8,
)
pol = CUDAMambaModel(cfg, device="cpu")
pol._load_portable(load_file(sys.argv[2]))
ref_m = CUDAMambaModel(cfg, device="cpu")
ref_m._load_portable(load_file(sys.argv[3]))

d = json.load(open(sys.argv[4]))
def unpack(b):
    return (
        np.array(b["inputs"], dtype=np.int64).reshape(b["batch_size"], b["seq_len"]),
        np.array(b["targets"], dtype=np.int64).reshape(b["batch_size"], b["seq_len"]),
        np.array(b["mask"], dtype=np.float32).reshape(b["batch_size"], b["seq_len"]),
    )
p_in, p_tgt, p_mask = unpack(d["pos"])
n_in, n_tgt, n_mask = unpack(d["neg"])

# 1. SFT
pol.zero_grad()
logits = pol.forward(p_in).float()
ce = F.cross_entropy(logits.reshape(-1, 64), torch.tensor(p_tgt).reshape(-1), reduction="none")
m = torch.tensor(p_mask).reshape(-1)
sft = (ce * m).sum() / torch.clamp(m.sum(), min=1.0)
sft.backward()
assert abs(float(sft.item()) - d["sft_loss"]) <= 1e-4, f"sft loss diff: {sft.item()} vs {d['sft_loss']}"
gdiff = float(np.max(np.abs(pol.embedding.weight.grad.numpy().ravel() - np.array(d["sft_emb_grad"], dtype=np.float32))))
assert gdiff <= 1e-4, f"sft emb grad diff: {gdiff}"

# 2. DPO
pol.zero_grad()
lp_c = _masked_seq_logprob(pol, p_in, p_tgt, p_mask)
lp_r = _masked_seq_logprob(pol, n_in, n_tgt, n_mask)
with torch.no_grad():
    lr_c = _masked_seq_logprob(ref_m, p_in, p_tgt, p_mask)
    lr_r = _masked_seq_logprob(ref_m, n_in, n_tgt, n_mask)
dpo = -F.logsigmoid(0.1 * ((lp_c - lr_c) - (lp_r - lr_r))).mean()
dpo.backward()
assert abs(float(dpo.item()) - d["dpo_loss"]) <= 1e-4, f"dpo loss diff: {dpo.item()} vs {d['dpo_loss']}"
gdiff = float(np.max(np.abs(pol.embedding.weight.grad.numpy().ravel() - np.array(d["dpo_emb_grad"], dtype=np.float32))))
assert gdiff <= 1e-4, f"dpo emb grad diff: {gdiff}"

# 3. GRPO/GSPO + Schulman KL
pol.zero_grad()
logp = _masked_seq_logprob(pol, p_in, p_tgt, p_mask)
adv = torch.tensor([1.0, -1.0], dtype=torch.float32)
seq_lens = torch.clamp(torch.tensor(p_mask).sum(dim=-1), min=1.0)
old_lp = torch.tensor([-23.8, -24.9], dtype=torch.float32)
ref_lp = torch.tensor([-24.0, -25.0], dtype=torch.float32)
ratio = torch.exp(torch.clamp((logp - old_lp) / seq_lens, -20.0, 20.0))
clipped = torch.clamp(ratio, 1.0 - 3e-4, 1.0 + 4e-4)
surr = torch.minimum(ratio * adv, clipped * adv)
diff = ref_lp - logp
kl = torch.exp(torch.clamp(diff, -50.0, 50.0)) - diff - 1.0
grpo = -surr.mean() + 0.04 * kl.mean()
grpo.backward()
assert abs(float(grpo.item()) - d["grpo_loss"]) <= 1e-4, f"grpo loss diff: {grpo.item()} vs {d['grpo_loss']}"
gdiff = float(np.max(np.abs(pol.embedding.weight.grad.numpy().ravel() - np.array(d["grpo_emb_grad"], dtype=np.float32))))
assert gdiff <= 1e-4, f"grpo emb grad diff: {gdiff}"
print("PYTHON_POSTTRAIN_PARITY_OK")
"#;
        let out = Command::new(&py)
            .args([
                "-c",
                script,
                repo_root.to_str().unwrap(),
                pol_path.to_str().unwrap(),
                ref_path.to_str().unwrap(),
                json_path.to_str().unwrap(),
            ])
            .output()
            .expect("spawn python posttrain parity check");
        assert!(
            out.status.success(),
            "Python posttrain parity failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn posttrain_checkpoint_resume_and_gorgon_serve_load() {
        use candle_core::Device as CandleDevice;
        use gorgon_serve::engine::{CandleGorgonEngine, Engine};

        use crate::checkpoint::CheckpointStore;
        use crate::data::StreamState;

        let cfg = small_mamba_cfg();
        let dev = Default::default();
        let dir = tempdir().unwrap();

        let grpo_jsonl = dir.path().join("grpo.jsonl");
        let group = GrpoRolloutGroup {
            prompt: vec![1, 2, 3],
            completions: vec![vec![4, 5, 6, 7], vec![8, 9, 10, 11]],
            rewards: vec![1.0, 0.2],
            ref_logp: Some(vec![-15.0, -15.5]),
            old_logp: Some(vec![-14.9, -15.4]),
        };
        fs::write(
            &grpo_jsonl,
            format!("{}\n", serde_json::to_string(&group).unwrap()),
        )
        .unwrap();
        let loaded = load_jsonl_records::<GrpoRolloutGroup>(&grpo_jsonl).unwrap();
        let batch = loaded[0].into_batch(0).unwrap();

        // Step 0 -> save via CheckpointStore -> reload -> Step 1 -> load in gorgon-serve
        let mut model = ActiveModel::<CpuAd>::init(&cfg, 5, &dev);
        let mut optim = build_fp32_master_adamw(0.01, 0.999).init();
        let l0 = grpo_loss(&model, &batch, GrpoConfig::default(), &[], &dev);
        let (m1, v0) = step_posttrain_loss(model, &mut optim, l0, 3e-4, 1.0);
        assert!(v0.is_finite());
        model = m1;

        let ckpt_dir = dir.path().join("ckpt");
        let mut store = CheckpointStore::open(&ckpt_dir).unwrap();
        store
            .save(
                &model,
                &cfg,
                &optim,
                1,
                14,
                StreamState {
                    cursor: 1,
                    ..StreamState::default()
                },
            )
            .unwrap();

        let mut resumed = ActiveModel::<CpuAd>::init(&cfg, 999, &dev);
        let (mut res_opt, meta) = store
            .load_latest(
                &mut resumed,
                build_fp32_master_adamw(0.01, 0.999).init(),
                &dev,
            )
            .unwrap()
            .expect("checkpoint saved");
        assert_eq!(meta.step, 1);

        let l1 = grpo_loss(&resumed, &batch, GrpoConfig::default(), &[], &dev);
        let (m2, v1) = step_posttrain_loss(resumed, &mut res_opt, l1, 3e-4, 1.0);
        assert!(v1.is_finite());
        store
            .save(
                &m2,
                &cfg,
                &res_opt,
                2,
                28,
                StreamState {
                    cursor: 2,
                    ..StreamState::default()
                },
            )
            .unwrap();

        let weights_path = store.latest_weights_path().unwrap().unwrap();
        let mut serve = CandleGorgonEngine::load_from_files(&weights_path, None, CandleDevice::Cpu)
            .expect("gorgon-serve loads post-trained checkpoint");
        let (prefill_logits, _) = serve.prefill(&[1, 2, 3, 4]).unwrap();
        assert_eq!(prefill_logits.seq_len, 4);
        assert_eq!(prefill_logits.vocab_size, cfg.vocab_size);
    }
}

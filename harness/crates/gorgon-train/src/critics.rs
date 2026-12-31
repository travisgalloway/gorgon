//! Auxiliary Decision Critic Heads (`critic_heads.<name>.*`, `#386`) consuming
//! post-norm trunk hidden states, with calibrated loss terms and `safetensors` I/O.
//!
//! Matches `src/model/cuda_backend.py::DecisionCriticHead`:
//! `h -> unweighted RMSNorm(eps=1e-6) -> Linear(d_model, hidden_dim) + bias -> GELU(tanh) -> Linear(hidden_dim, n_classes) + bias`.

use std::collections::BTreeMap;

use burn::module::ParamId;
use burn::prelude::*;
use burn::tensor::activation::log_softmax;
use burn::tensor::{FloatDType, Int};
use gorgon_config::{CriticConfig, ModelConfig};
use safetensors::SafeTensors;

use crate::model::{make_named_param, LinearParam};
use crate::{Result, TrainError};

const CRITIC_RMS_EPS: f64 = 1e-6;
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;

/// Tanh-approximated GELU matching PyTorch `F.gelu(x, approximate="tanh")`.
fn gelu_tanh<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    let x3 = x.clone() * x.clone() * x.clone();
    let inner = (x.clone() + x3 * 0.044_715) * SQRT_2_OVER_PI;
    x * (inner.tanh() + 1.0) * 0.5
}

/// One auxiliary Decision Critic Head (`critic_heads.{name}.*`).
#[derive(Module, Debug)]
pub struct DecisionCriticHead<B: Backend> {
    pub l1: LinearParam<B>,
    pub l2: LinearParam<B>,
    name: String,
    primitive: String,
    n_classes: usize,
    temperature: f64,
    loss_weight: f64,
}

impl<B: Backend> DecisionCriticHead<B> {
    pub fn init(name: &str, cfg: &CriticConfig, seed: u64, device: &B::Device) -> Self {
        let prefix = format!("critic_heads.{name}");
        let l1 = LinearParam::init_seeded(
            &format!("{prefix}.l1"),
            cfg.d_model,
            cfg.hidden_dim,
            true,
            (1.0 / cfg.d_model as f64).sqrt() * 0.5,
            seed.wrapping_add(11),
            device,
        );
        let l2 = LinearParam::init_seeded(
            &format!("{prefix}.l2"),
            cfg.hidden_dim,
            cfg.n_classes,
            true,
            (1.0 / cfg.hidden_dim as f64).sqrt() * 0.5,
            seed.wrapping_add(23),
            device,
        );
        Self {
            l1,
            l2,
            name: name.to_string(),
            primitive: cfg.primitive.clone(),
            n_classes: cfg.n_classes,
            temperature: cfg.temperature.max(1e-6),
            loss_weight: cfg.loss_weight,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn primitive(&self) -> &str {
        &self.primitive
    }

    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    pub fn temperature(&self) -> f64 {
        self.temperature
    }

    pub fn loss_weight(&self) -> f64 {
        self.loss_weight
    }

    /// Raw logits of shape `(B, L, n_classes)` from post-norm hidden states `(B, L, d_model)`.
    pub fn forward_logits(&self, h: Tensor<B, 3>) -> Tensor<B, 3> {
        let orig_dtype = h.dtype();
        let h32 = h.cast(FloatDType::F32);
        let mean_sq = (h32.clone() * h32.clone()).mean_dim(2);
        let inv_rms = (mean_sq + CRITIC_RMS_EPS).sqrt().recip();
        let normed = (h32 * inv_rms).cast(orig_dtype);
        let hidden = gelu_tanh(self.l1.forward_3d(normed));
        self.l2.forward_3d(hidden)
    }

    /// Temperature-scaled binary cross-entropy with logits for `n_classes == 1` heads (`noul`, etc.).
    pub fn binary_calibrated_loss(
        &self,
        logits: Tensor<B, 3>,
        labels: &[f32],
        device: &B::Device,
    ) -> Tensor<B, 1> {
        let [b, l, c] = logits.dims();
        debug_assert_eq!(c, 1);
        let n = b * l;
        let z = logits.reshape([n]).cast(FloatDType::F32) / self.temperature;
        let y = Tensor::<B, 1>::from_data(TensorData::new(labels[..n].to_vec(), [n]), device)
            .cast(FloatDType::F32);
        // Stable BCE-with-logits: max(z, 0) - z * y + log(1 + exp(-|z|))
        let pos = z.clone().clamp_min(0.0);
        let abs_z = z.clone().abs();
        let loss = pos - z * y + (abs_z.neg().exp() + 1.0).log();
        loss.mean() * self.loss_weight
    }

    /// Temperature-scaled multiclass cross-entropy for `n_classes > 1` heads.
    pub fn multiclass_calibrated_loss(
        &self,
        logits: Tensor<B, 3>,
        labels: &[i64],
        device: &B::Device,
    ) -> Tensor<B, 1> {
        let [b, l, c] = logits.dims();
        let n = b * l;
        let scaled = logits.reshape([n, c]).cast(FloatDType::F32) / self.temperature;
        let log_probs = log_softmax(scaled, 1);
        let idx =
            Tensor::<B, 2, Int>::from_data(TensorData::new(labels[..n].to_vec(), [n, 1]), device);
        log_probs.gather(1, idx).reshape([n]).neg().mean() * self.loss_weight
    }

    pub fn param_specs(&self, out: &mut Vec<(ParamId, String, usize)>) {
        let prefix = format!("critic_heads.{}", self.name);
        out.push((self.l1.weight.id, format!("{prefix}.l1.weight"), 2));
        if let Some(ref b) = self.l1.bias {
            out.push((b.id, format!("{prefix}.l1.bias"), 1));
        }
        out.push((self.l2.weight.id, format!("{prefix}.l2.weight"), 2));
        if let Some(ref b) = self.l2.bias {
            out.push((b.id, format!("{prefix}.l2.bias"), 1));
        }
    }

    pub fn write_safetensors(
        &self,
        tensors: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    ) -> Result<()> {
        let prefix = format!("critic_heads.{}", self.name);
        insert_tensor(
            tensors,
            &format!("{prefix}.l1.weight"),
            self.l1.weight.val(),
        )?;
        if let Some(ref b) = self.l1.bias {
            insert_tensor(tensors, &format!("{prefix}.l1.bias"), b.val())?;
        }
        insert_tensor(
            tensors,
            &format!("{prefix}.l2.weight"),
            self.l2.weight.val(),
        )?;
        if let Some(ref b) = self.l2.bias {
            insert_tensor(tensors, &format!("{prefix}.l2.bias"), b.val())?;
        }
        Ok(())
    }

    pub fn load_safetensors(&mut self, st: &SafeTensors<'_>, device: &B::Device) -> Result<()> {
        let prefix = format!("critic_heads.{}", self.name);
        self.l1.weight = make_named_param(
            &format!("{prefix}.l1.weight"),
            load_st_2d(st, &format!("{prefix}.l1.weight"), device)?,
        );
        if self.l1.bias.is_some() {
            self.l1.bias = Some(make_named_param(
                &format!("{prefix}.l1.bias"),
                load_st_1d(st, &format!("{prefix}.l1.bias"), device)?,
            ));
        }
        self.l2.weight = make_named_param(
            &format!("{prefix}.l2.weight"),
            load_st_2d(st, &format!("{prefix}.l2.weight"), device)?,
        );
        if self.l2.bias.is_some() {
            self.l2.bias = Some(make_named_param(
                &format!("{prefix}.l2.bias"),
                load_st_1d(st, &format!("{prefix}.l2.bias"), device)?,
            ));
        }
        Ok(())
    }
}

/// Collection of named Decision Critic Heads configured via `ModelConfig::critic_heads`.
#[derive(Module, Debug)]
pub struct CriticHeadSet<B: Backend> {
    pub heads: Vec<DecisionCriticHead<B>>,
}

impl<B: Backend> CriticHeadSet<B> {
    pub fn init(cfg: &ModelConfig, seed: u64, device: &B::Device) -> Self {
        let heads = cfg
            .critic_heads
            .iter()
            .enumerate()
            .map(|(i, (name, hcfg))| {
                DecisionCriticHead::init(
                    name,
                    hcfg,
                    seed.wrapping_add((i as u64 + 1) * 50_021),
                    device,
                )
            })
            .collect();
        Self { heads }
    }

    pub fn is_empty(&self) -> bool {
        self.heads.is_empty()
    }

    pub fn forward_all(&self, h_post_norm: Tensor<B, 3>) -> BTreeMap<String, Tensor<B, 3>> {
        let mut out = BTreeMap::new();
        for head in &self.heads {
            out.insert(
                head.name().to_string(),
                head.forward_logits(h_post_norm.clone()),
            );
        }
        out
    }

    pub fn param_specs(&self, out: &mut Vec<(ParamId, String, usize)>) {
        for head in &self.heads {
            head.param_specs(out);
        }
    }

    pub fn write_safetensors(
        &self,
        tensors: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    ) -> Result<()> {
        for head in &self.heads {
            head.write_safetensors(tensors)?;
        }
        Ok(())
    }

    pub fn load_safetensors(&mut self, st: &SafeTensors<'_>, device: &B::Device) -> Result<()> {
        for head in &mut self.heads {
            head.load_safetensors(st, device)?;
        }
        Ok(())
    }
}

fn insert_tensor<B: Backend, const D: usize>(
    tensors: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    name: &str,
    tensor: Tensor<B, D>,
) -> Result<()> {
    let shape = tensor.dims().to_vec();
    let vals: Vec<f32> = tensor
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .map_err(|e| TrainError::Invalid(format!("export tensor {name}: {e:?}")))?;
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    tensors.insert(name.to_string(), (shape, bytes));
    Ok(())
}

fn read_st_f32(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let view = st
        .tensor(name)
        .map_err(|e| TrainError::Invalid(format!("missing safetensors key {name}: {e}")))?;
    let shape = view.shape().to_vec();
    let raw = view.data();
    let vals: Vec<f32> = match view.dtype() {
        safetensors::Dtype::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        safetensors::Dtype::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes(*c).to_f32())
            .collect(),
        safetensors::Dtype::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes(*c).to_f32())
            .collect(),
        other => {
            return Err(TrainError::Invalid(format!(
                "unsupported dtype {other:?} for {name}"
            )))
        }
    };
    Ok((shape, vals))
}

fn load_st_1d<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    device: &B::Device,
) -> Result<Tensor<B, 1>> {
    let (shape, vals) = read_st_f32(st, name)?;
    if shape.len() != 1 {
        return Err(TrainError::Invalid(format!(
            "expected 1D tensor for {name}, got {shape:?}"
        )));
    }
    Ok(Tensor::from_data(TensorData::new(vals, [shape[0]]), device))
}

fn load_st_2d<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    let (shape, vals) = read_st_f32(st, name)?;
    if shape.len() != 2 {
        return Err(TrainError::Invalid(format!(
            "expected 2D tensor for {name}, got {shape:?}"
        )));
    }
    Ok(Tensor::from_data(
        TensorData::new(vals, [shape[0], shape[1]]),
        device,
    ))
}

#[cfg(test)]
mod tests {
    use burn::backend::{Autodiff, NdArray};
    use safetensors::tensor::{Dtype as StDtype, TensorView};

    use super::*;
    use crate::conformance::{assert_allclose, toy_test_config, FP32_ATOL, FP32_RTOL};

    type CpuAd = Autodiff<NdArray<f32>>;

    #[test]
    fn critic_heads_forward_calibrated_loss_and_safetensors_roundtrip() {
        let mut cfg = toy_test_config();
        cfg.d_model = 32;
        cfg.critic_heads.insert(
            "noul".to_string(),
            CriticConfig {
                primitive: "noul".to_string(),
                d_model: 32,
                hidden_dim: 16,
                n_classes: 1,
                temperature: 1.5,
                loss_weight: 0.25,
            },
        );
        cfg.critic_heads.insert(
            "route".to_string(),
            CriticConfig {
                primitive: "route".to_string(),
                d_model: 32,
                hidden_dim: 16,
                n_classes: 3,
                temperature: 1.0,
                loss_weight: 0.5,
            },
        );
        let dev = Default::default();
        let set = CriticHeadSet::<CpuAd>::init(&cfg, 7, &dev);
        assert_eq!(set.heads.len(), 2);

        let h_vals: Vec<f32> = (0..2 * 8 * 32)
            .map(|i| ((i * 13 % 37) as f32 - 18.0) * 0.05)
            .collect();
        let h =
            Tensor::<CpuAd, 3>::from_data(TensorData::new(h_vals, [2, 8, 32]), &dev).require_grad();
        let outs = set.forward_all(h.clone());
        assert_eq!(outs["noul"].dims(), [2, 8, 1]);
        assert_eq!(outs["route"].dims(), [2, 8, 3]);

        // Calibrated BCE + multiclass CE losses are finite and produce non-zero gradients
        let noul_head = set.heads.iter().find(|x| x.name() == "noul").unwrap();
        let route_head = set.heads.iter().find(|x| x.name() == "route").unwrap();
        let bin_labels: Vec<f32> = (0..16).map(|i| (i % 2) as f32).collect();
        let mc_labels: Vec<i64> = (0..16).map(|i| (i % 3) as i64).collect();
        let total = noul_head.binary_calibrated_loss(outs["noul"].clone(), &bin_labels, &dev)
            + route_head.multiclass_calibrated_loss(outs["route"].clone(), &mc_labels, &dev);
        let total_v = total.clone().into_data().to_vec::<f32>().unwrap()[0];
        assert!(total_v.is_finite() && total_v > 0.0);
        let grads = total.backward();
        let h_grad = h.grad(&grads).unwrap().into_data().to_vec::<f32>().unwrap();
        assert!(h_grad.iter().any(|v| v.abs() > 1e-7));

        // Safetensors roundtrip preserves exact logits
        let mut raw_map = BTreeMap::new();
        set.write_safetensors(&mut raw_map).unwrap();
        let views: Vec<(String, TensorView<'_>)> = raw_map
            .iter()
            .map(|(k, (sh, b))| {
                (
                    k.clone(),
                    TensorView::new(StDtype::F32, sh.clone(), b).unwrap(),
                )
            })
            .collect();
        let st_bytes = safetensors::serialize(views, &None).unwrap();
        let st = SafeTensors::deserialize(&st_bytes).unwrap();

        let mut reloaded = CriticHeadSet::<CpuAd>::init(&cfg, 999, &dev);
        reloaded.load_safetensors(&st, &dev).unwrap();
        let outs2 = reloaded.forward_all(h);
        for name in ["noul", "route"] {
            assert_allclose(
                &outs[name].clone().into_data().to_vec::<f32>().unwrap(),
                &outs2[name].clone().into_data().to_vec::<f32>().unwrap(),
                FP32_RTOL,
                FP32_ATOL,
                &format!("critic_{name}_safetensors_roundtrip"),
            );
        }
    }
}

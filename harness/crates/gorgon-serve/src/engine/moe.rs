//! SwiGLU Mixture-of-Experts (MoE) block with shared experts, optional Stable LatentMoE
//! bottleneck + post-aggregation RMSNorm (#548), and `MoE-Spec` expert-union budgeting.

use std::collections::HashSet;

use candle_core::{DType, Tensor, D};

use crate::engine::config::ModelConfig;
use crate::engine::ops::{silu, RmsNorm};
use crate::engine::quant::{LinearLayer, WeightStore};
use crate::error::Result;

/// Single SwiGLU expert: `down(silu(gate(x)) * up(x))`.
#[derive(Debug, Clone)]
pub struct Expert {
    pub gate: LinearLayer,
    pub up: LinearLayer,
    pub down: LinearLayer,
}

impl Expert {
    pub fn load(store: &WeightStore, prefix: &str) -> Result<Self> {
        Ok(Self {
            gate: store.get_linear(&format!("{prefix}.gate"), false)?,
            up: store.get_linear(&format!("{prefix}.up"), false)?,
            down: store.get_linear(&format!("{prefix}.down"), false)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = silu(&self.gate.forward(x)?)?;
        let u = self.up.forward(x)?;
        self.down.forward(&(g * u)?)
    }
}

/// Optional Stable LatentMoE bottleneck projections (`d_model -> l -> experts -> RMSNorm(l) -> d_model`).
#[derive(Debug, Clone)]
pub struct LatentMoEProj {
    pub down: LinearLayer,
    pub norm: RmsNorm,
    pub up: LinearLayer,
}

/// Sparse MoE FFN block matching `src/model/cuda_backend.py::MoEBlock`.
#[derive(Debug, Clone)]
pub struct MoEBlock {
    pub norm: RmsNorm,
    pub router: LinearLayer,
    pub latent: Option<LatentMoEProj>,
    pub experts: Vec<Expert>,
    pub shared_experts: Vec<Expert>,
    pub route_bias: Option<Vec<f32>>,
    pub n_experts: usize,
    pub top_k: usize,
}

impl MoEBlock {
    pub fn load(
        store: &WeightStore,
        prefix: &str,
        config: &ModelConfig,
        route_bias: Option<Vec<f32>>,
    ) -> Result<Self> {
        let norm = RmsNorm::new(store.get_f32(&format!("{prefix}.norm.weight"))?);
        let router = store.get_linear(&format!("{prefix}.router"), false)?;
        let latent = if config.moe_latent_dim.is_some() {
            Some(LatentMoEProj {
                down: store.get_linear(&format!("{prefix}.latent_down"), false)?,
                norm: RmsNorm::new(store.get_f32(&format!("{prefix}.latent_norm.weight"))?),
                up: store.get_linear(&format!("{prefix}.latent_up"), false)?,
            })
        } else {
            None
        };
        let mut experts = Vec::with_capacity(config.n_experts);
        for e in 0..config.n_experts {
            experts.push(Expert::load(store, &format!("{prefix}.experts.{e}"))?);
        }
        let mut shared_experts = Vec::with_capacity(config.n_shared_experts);
        for s in 0..config.n_shared_experts {
            shared_experts.push(Expert::load(
                store,
                &format!("{prefix}.shared_experts.{s}"),
            )?);
        }
        Ok(Self {
            norm,
            router,
            latent,
            experts,
            shared_experts,
            route_bias,
            n_experts: config.n_experts,
            top_k: config.top_k,
        })
    }

    /// Select top-k expert indices and renormalized weights per token.
    ///
    /// When `moe_budget` is `Some(budget)` and the union of selected experts across a
    /// multi-token verification block exceeds `budget`, restricts routing to the top
    /// `budget` experts by summed router probability across the block (MoE-Spec),
    /// while shared experts remain unaffected.
    fn select_routes(
        &self,
        logits_2d: &[Vec<f32>],
        probs_2d: &[Vec<f32>],
        moe_budget: Option<usize>,
    ) -> Vec<Vec<(usize, f32)>> {
        let n_tokens = probs_2d.len();
        let e = self.n_experts;
        let k = self.top_k.min(e);

        // Compute initial per-token top-k matching Python's stable descending argsort tie-break.
        let mut per_token_ids: Vec<Vec<usize>> = Vec::with_capacity(n_tokens);
        let mut union: HashSet<usize> = HashSet::new();

        for t in 0..n_tokens {
            let mut order: Vec<usize> = (0..e).collect();
            order.sort_by(|&a, &b| {
                let sa = match &self.route_bias {
                    Some(bias) => logits_2d[t][a] + bias[a],
                    None => probs_2d[t][a],
                };
                let sb = match &self.route_bias {
                    Some(bias) => logits_2d[t][b] + bias[b],
                    None => probs_2d[t][b],
                };
                sb.total_cmp(&sa).then_with(|| a.cmp(&b))
            });
            let mut topk: Vec<usize> = order.into_iter().take(k).collect();
            topk.sort_unstable();
            for &id in &topk {
                union.insert(id);
            }
            per_token_ids.push(topk);
        }

        // Apply MoE-Spec budget cap if requested and exceeded.
        if let Some(budget) = moe_budget {
            let cap = budget.max(k).min(e);
            if n_tokens > 1 && union.len() > cap {
                let mut scores = vec![0.0f32; e];
                for p in probs_2d {
                    for (idx, &val) in p.iter().enumerate() {
                        scores[idx] += val;
                    }
                }
                let mut all_ids: Vec<usize> = (0..e).collect();
                all_ids.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
                let allowed: HashSet<usize> = all_ids.into_iter().take(cap).collect();

                for t in 0..n_tokens {
                    let mut order: Vec<usize> = allowed.iter().copied().collect();
                    order.sort_by(|&a, &b| {
                        let sa = match &self.route_bias {
                            Some(bias) => logits_2d[t][a] + bias[a],
                            None => probs_2d[t][a],
                        };
                        let sb = match &self.route_bias {
                            Some(bias) => logits_2d[t][b] + bias[b],
                            None => probs_2d[t][b],
                        };
                        sb.total_cmp(&sa).then_with(|| a.cmp(&b))
                    });
                    let mut topk: Vec<usize> = order.into_iter().take(k).collect();
                    topk.sort_unstable();
                    per_token_ids[t] = topk;
                }
            }
        }

        // Renormalize kept probabilities per token.
        let mut routes = Vec::with_capacity(n_tokens);
        for (t, ids) in per_token_ids.into_iter().enumerate() {
            let denom: f32 = ids.iter().map(|&id| probs_2d[t][id]).sum();
            let denom = if denom > 1e-12 { denom } else { 1.0 };
            let pairs = ids
                .into_iter()
                .map(|id| (id, probs_2d[t][id] / denom))
                .collect();
            routes.push(pairs);
        }
        routes
    }

    /// Forward pass for `x` of shape `(1, L, d_model)` or `(1, d_model)`.
    ///
    /// Returns `(output, active_routed_expert_count)`.
    pub fn forward_with_budget(
        &self,
        x: &Tensor,
        return_delta: bool,
        moe_budget: Option<usize>,
    ) -> Result<(Tensor, usize)> {
        let orig_dims = x.dims().to_vec();
        let d_model = *orig_dims.last().expect("non-empty dims");
        let n_tokens: usize = orig_dims[..orig_dims.len() - 1].iter().product();
        let xn = self.norm.forward(x)?;
        let xn_2d = xn.reshape((n_tokens, d_model))?;

        let logits = self.router.forward(&xn_2d)?; // (N, E)
        let probs = candle_nn::ops::softmax_last_dim(&logits.to_dtype(DType::F32)?)?;
        let logits_vec = logits.to_vec2::<f32>()?;
        let probs_vec = probs.to_vec2::<f32>()?;

        let routes = self.select_routes(&logits_vec, &probs_vec, moe_budget);
        let mut active_experts: HashSet<usize> = HashSet::new();
        for r in &routes {
            for &(eid, _) in r {
                active_experts.insert(eid);
            }
        }

        let x_routed = match &self.latent {
            Some(lat) => lat.down.forward(&xn_2d)?,
            None => xn_2d.clone(),
        };
        let d_routed = x_routed.dim(D::Minus1)?;

        // Dispatch per token only to its selected top_k experts.
        let mut token_outs = Vec::with_capacity(n_tokens);
        for (t, pairs) in routes.iter().enumerate() {
            let x_t = x_routed.narrow(0, t, 1)?; // (1, d_routed)
            let mut acc = Tensor::zeros((1, d_routed), DType::F32, x.device())?;
            for &(eid, weight) in pairs {
                let e_out = self.experts[eid].forward(&x_t)?;
                acc = (acc + (e_out * (weight as f64))?)?;
            }
            token_outs.push(acc);
        }
        let refs: Vec<&Tensor> = token_outs.iter().collect();
        let mut y_2d = Tensor::cat(&refs, 0)?; // (N, d_routed)

        if let Some(lat) = &self.latent {
            let normed = lat.norm.forward(&y_2d)?;
            y_2d = lat.up.forward(&normed)?;
        }

        for se in &self.shared_experts {
            let se_out = se.forward(&xn_2d)?;
            y_2d = (y_2d + se_out)?;
        }

        let delta = y_2d.reshape(orig_dims.as_slice())?;
        let out = if return_delta { delta } else { (x + delta)? };
        Ok((out, active_experts.len()))
    }
}

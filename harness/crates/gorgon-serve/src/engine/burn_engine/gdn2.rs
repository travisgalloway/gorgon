//! Optional Phase-Rotated Trapezoidal GDN-2 recurrent mixer for `BurnGorgonEngine`.

use gorgon_kernels::common::rms_norm_cpu;
use gorgon_kernels::mamba2_step::conv1d_silu_step_cpu;

use crate::engine::burn_engine::attention::apply_rope_single;
use crate::engine::burn_engine::quant::{BurnWeightStore, CpuLinear};
use crate::engine::config::ModelConfig;
use crate::error::Result;

#[derive(Debug, Clone)]
pub struct BurnGdn2State {
    pub conv_state: Vec<f32>,
    pub s_state: Vec<f32>,
    pub prev_v: Vec<f32>,
    pub pos_offset: usize,
}

#[derive(Debug, Clone)]
pub struct BurnGdn2Replay {
    pub pre_state: BurnGdn2State,
    pub x_seq: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct CpuGdn2Block {
    pub norm_w: Vec<f32>,
    pub qkv_proj: CpuLinear,
    pub g_proj: CpuLinear,
    pub alpha_proj: CpuLinear,
    pub b_proj: CpuLinear,
    pub w_proj: CpuLinear,
    pub gamma_proj: Option<CpuLinear>,
    pub conv_w: Vec<f32>,
    pub conv_b: Vec<f32>,
    pub out_norm_w: Vec<f32>,
    pub out_proj: CpuLinear,
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub d_gdn: usize,
    pub conv_width: usize,
    pub use_rope: bool,
    pub use_trapezoidal: bool,
}

fn safe_l2_norm_heads(x: &mut [f32], n_heads: usize, head_dim: usize, eps: f32) {
    for h in 0..n_heads {
        let base = h * head_dim;
        let mut sum_sq = 0.0_f32;
        for d in 0..head_dim {
            let v = x[base + d];
            sum_sq += v * v;
        }
        let inv = 1.0_f32 / (sum_sq + eps).sqrt();
        for d in 0..head_dim {
            x[base + d] *= inv;
        }
    }
}

#[inline]
fn sigmoid_f32(v: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-v).exp())
}

#[inline]
fn silu_f32(v: f32) -> f32 {
    v * sigmoid_f32(v)
}

impl CpuGdn2Block {
    pub fn load(store: &BurnWeightStore, prefix: &str, config: &ModelConfig) -> Result<Self> {
        let norm_w = store.get_f32_vec(&format!("{prefix}.norm.weight"))?.0;
        let qkv_proj = store.get_linear_cpu(&format!("{prefix}.qkv_proj"), false)?;
        let g_proj = store.get_linear_cpu(&format!("{prefix}.g_proj"), false)?;
        let alpha_proj = store.get_linear_cpu(&format!("{prefix}.alpha_proj"), true)?;
        let b_proj = store.get_linear_cpu(&format!("{prefix}.b_proj"), true)?;
        let w_proj = store.get_linear_cpu(&format!("{prefix}.w_proj"), true)?;
        let gamma_proj = if config.gdn_use_trapezoidal {
            Some(store.get_linear_cpu(&format!("{prefix}.gamma_proj"), true)?)
        } else {
            None
        };
        let conv_w = store.get_conv1d_weight(
            &format!("{prefix}.conv.weight"),
            3 * config.gdn_d_inner(),
            config.gdn_conv_width,
        )?;
        let conv_b = store.get_f32_vec(&format!("{prefix}.conv.bias"))?.0;
        let out_norm_w = store.get_f32_vec(&format!("{prefix}.out_norm.weight"))?.0;
        let out_proj = store.get_linear_cpu(&format!("{prefix}.out_proj"), false)?;

        Ok(Self {
            norm_w,
            qkv_proj,
            g_proj,
            alpha_proj,
            b_proj,
            w_proj,
            gamma_proj,
            conv_w,
            conv_b,
            out_norm_w,
            out_proj,
            d_model: config.d_model,
            n_heads: config.gdn_n_heads_resolved(),
            head_dim: config.gdn_head_dim,
            d_gdn: config.gdn_d_inner(),
            conv_width: config.gdn_conv_width,
            use_rope: config.gdn_use_rope_phase,
            use_trapezoidal: config.gdn_use_trapezoidal,
        })
    }

    pub fn init_state(&self) -> BurnGdn2State {
        BurnGdn2State {
            conv_state: vec![0.0_f32; (self.conv_width - 1) * 3 * self.d_gdn],
            s_state: vec![0.0_f32; self.n_heads * self.head_dim * self.head_dim],
            prev_v: vec![0.0_f32; self.d_gdn],
            pos_offset: 0,
        }
    }

    pub fn step(&self, x: &[f32], state: &mut BurnGdn2State, return_delta: bool) -> Vec<f32> {
        let xn = rms_norm_cpu(x, &self.norm_w, 1, self.d_model, 1e-5);
        let qkv_pre = self.qkv_proj.gemv(&xn);
        let g_gate = self.g_proj.gemv(&xn);
        let alpha: Vec<f32> = self
            .alpha_proj
            .gemv(&xn)
            .into_iter()
            .map(sigmoid_f32)
            .collect();
        let b: Vec<f32> = self
            .b_proj
            .gemv(&xn)
            .into_iter()
            .map(|v| sigmoid_f32(v) * 2.0)
            .collect();
        let w: Vec<f32> = self
            .w_proj
            .gemv(&xn)
            .into_iter()
            .map(|v| sigmoid_f32(v) * 2.0)
            .collect();
        let gamma: Option<Vec<f32>> = self
            .gamma_proj
            .as_ref()
            .map(|gp| gp.gemv(&xn).into_iter().map(sigmoid_f32).collect());

        let (qkv, next_conv) = conv1d_silu_step_cpu(
            &qkv_pre,
            &state.conv_state,
            &self.conv_w,
            &self.conv_b,
            3 * self.d_gdn,
            self.conv_width,
        );
        state.conv_state = next_conv;

        let mut q = qkv[..self.d_gdn].to_vec();
        let mut k = qkv[self.d_gdn..2 * self.d_gdn].to_vec();
        let v = &qkv[2 * self.d_gdn..3 * self.d_gdn];

        safe_l2_norm_heads(&mut q, self.n_heads, self.head_dim, 1e-6);
        safe_l2_norm_heads(&mut k, self.n_heads, self.head_dim, 1e-6);

        if self.use_rope {
            apply_rope_single(
                &mut q,
                self.n_heads,
                self.head_dim,
                state.pos_offset,
                10000.0,
            );
            apply_rope_single(
                &mut k,
                self.n_heads,
                self.head_dim,
                state.pos_offset,
                10000.0,
            );
        }

        let mut y_h = vec![0.0_f32; self.d_gdn];
        let d = self.head_dim;
        for h in 0..self.n_heads {
            let h_base = h * d;
            let s_base = h * d * d;
            let a_h = alpha[h];
            let b_h = b[h];
            let w_h = w[h];

            let mut v_bar = vec![0.0_f32; d];
            if let Some(ref gam) = gamma {
                let g_h = gam[h];
                for j in 0..d {
                    let vj = v[h_base + j];
                    v_bar[j] = vj * (1.0 - g_h) + state.prev_v[h_base + j] * g_h;
                    state.prev_v[h_base + j] = vj;
                }
            } else {
                v_bar.copy_from_slice(&v[h_base..h_base + d]);
            }

            // s_hat = alpha * s_state; sk[j] = sum_i s_hat[i, j] * k[i]
            let mut sk = vec![0.0_f32; d];
            for i in 0..d {
                let ki = k[h_base + i];
                let row_base = s_base + i * d;
                for (j, sk_j) in sk.iter_mut().enumerate().take(d) {
                    let sh = state.s_state[row_base + j] * a_h;
                    state.s_state[row_base + j] = sh;
                    *sk_j += sh * ki;
                }
            }

            // u[j] = v_bar[j] * w_h - sk[j] * b_h; s_new[i, j] = s_hat[i, j] + k[i] * u[j]
            let mut u = vec![0.0_f32; d];
            for j in 0..d {
                u[j] = v_bar[j] * w_h - sk[j] * b_h;
            }
            for i in 0..d {
                let ki = k[h_base + i];
                let qi = q[h_base + i];
                let row_base = s_base + i * d;
                for j in 0..d {
                    let sn = state.s_state[row_base + j] + ki * u[j];
                    state.s_state[row_base + j] = sn;
                    y_h[h_base + j] += sn * qi;
                }
            }
        }
        state.pos_offset += 1;

        let mut y = rms_norm_cpu(&y_h, &self.out_norm_w, self.n_heads, self.head_dim, 1e-5);
        for (yv, &gv) in y.iter_mut().zip(g_gate.iter()) {
            *yv *= silu_f32(gv);
        }
        let mut delta = self.out_proj.gemv(&y);
        if !return_delta {
            for (dv, &xv) in delta.iter_mut().zip(x.iter()) {
                *dv += xv;
            }
        }
        delta
    }

    pub fn rollback_state(&self, replay: &BurnGdn2Replay, accepted: usize) -> BurnGdn2State {
        let mut st = replay.pre_state.clone();
        for xt in replay.x_seq.iter().take(accepted) {
            let _ = self.step(xt, &mut st, true);
        }
        st
    }
}

#[cfg(test)]
mod tests {
    use super::{safe_l2_norm_heads, BurnGdn2Replay, CpuGdn2Block};
    use crate::engine::burn_engine::build_random_safetensors_for_test;
    use crate::engine::burn_engine::quant::BurnWeightStore;
    use crate::engine::config::ModelConfig;

    fn max_rel_err(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let scale = a
            .iter()
            .chain(b.iter())
            .map(|v| v.abs())
            .fold(1e-6_f32, f32::max);
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs() / scale)
            .fold(0.0_f32, f32::max)
    }

    fn toy_gdn2_config(use_rope: bool, use_trapezoidal: bool) -> ModelConfig {
        serde_json::from_str(&format!(
            r#"{{
                "d_model": 64,
                "n_layers": 1,
                "d_state": 8,
                "expand": 2,
                "d_conv": 4,
                "head_dim": 16,
                "vocab_size": 64,
                "chunk_size": 4,
                "block_mode": "paired",
                "recurrent_mixer": "gdn2",
                "gdn_n_heads": 4,
                "gdn_head_dim": 16,
                "gdn_conv_width": 4,
                "gdn_use_rope_phase": {use_rope},
                "gdn_use_trapezoidal": {use_trapezoidal},
                "n_experts": 2,
                "top_k": 1,
                "n_shared_experts": 0,
                "moe_d_ff": 64
            }}"#
        ))
        .unwrap()
    }

    #[test]
    fn cpu_gdn2_rope_trapezoidal_rollback_and_return_delta_parity() {
        for (use_rope, use_trapezoidal) in [(true, true), (false, false)] {
            let mut cfg = toy_gdn2_config(use_rope, use_trapezoidal);
            let bytes = build_random_safetensors_for_test(&mut cfg, false, 5151);
            let store = BurnWeightStore::from_bytes(bytes, cfg.quant.clone()).unwrap();
            let block = CpuGdn2Block::load(&store, "layers.0.mixer", &cfg).unwrap();

            let make_x = |t: usize| -> Vec<f32> {
                (0..cfg.d_model)
                    .map(|i| (((t * 19 + i * 5 + 2) as f32) * 0.06).cos() * 0.4)
                    .collect()
            };

            let mut base_state = block.init_state();
            for t in 0..2 {
                let _ = block.step(&make_x(t), &mut base_state, false);
            }
            assert_eq!(base_state.pos_offset, 2);

            // return_delta parity
            let x_probe = make_x(77);
            let mut st_full = base_state.clone();
            let mut st_delta = base_state.clone();
            let y_full = block.step(&x_probe, &mut st_full, false);
            let delta = block.step(&x_probe, &mut st_delta, true);
            let y_reconstructed: Vec<f32> = delta
                .iter()
                .zip(x_probe.iter())
                .map(|(d, x)| d + x)
                .collect();
            assert!(
                max_rel_err(&y_reconstructed, &y_full) <= 1e-5,
                "gdn2 return_delta mismatch (rope={use_rope}, trap={use_trapezoidal})"
            );

            // Rollback across accepted = 0, 2, M=4
            let seq_xs: Vec<Vec<f32>> = (2..6).map(make_x).collect();
            let replay = BurnGdn2Replay {
                pre_state: base_state.clone(),
                x_seq: seq_xs.clone(),
            };
            let follow_x = make_x(30);

            for accepted in [0usize, 2, seq_xs.len()] {
                let mut rolled = block.rollback_state(&replay, accepted);
                let mut seq_ref = base_state.clone();
                for x in seq_xs.iter().take(accepted) {
                    let _ = block.step(x, &mut seq_ref, false);
                }

                assert_eq!(rolled.pos_offset, seq_ref.pos_offset);
                assert!(max_rel_err(&rolled.conv_state, &seq_ref.conv_state) <= 1e-5);
                assert!(max_rel_err(&rolled.s_state, &seq_ref.s_state) <= 1e-5);
                assert!(max_rel_err(&rolled.prev_v, &seq_ref.prev_v) <= 1e-5);

                let y_rolled = block.step(&follow_x, &mut rolled, false);
                let y_ref = block.step(&follow_x, &mut seq_ref, false);
                assert!(
                    max_rel_err(&y_rolled, &y_ref) <= 1e-5,
                    "gdn2 post-rollback mismatch at accepted={accepted} (rope={use_rope}, trap={use_trapezoidal})"
                );
            }
        }
    }

    #[test]
    fn safe_l2_norm_heads_handles_zero_and_large_vectors() {
        let mut zeros = vec![0.0_f32; 8];
        safe_l2_norm_heads(&mut zeros, 2, 4, 1e-6);
        assert!(zeros.iter().all(|v| v.is_finite() && *v == 0.0));

        let mut large = vec![1e15_f32, -1e15_f32, 0.0, 0.0, 3e14_f32, 4e14_f32, 0.0, 0.0];
        safe_l2_norm_heads(&mut large, 2, 4, 1e-6);
        assert!(large.iter().all(|v| v.is_finite()));
        for h in 0..2 {
            let norm_sq: f32 = large[h * 4..(h + 1) * 4].iter().map(|v| v * v).sum();
            assert!(
                (norm_sq - 1.0).abs() <= 1e-4,
                "head {h} expected unit norm, got norm_sq={norm_sq}"
            );
        }
    }
}

//! Conformance & parity checks mirroring `src/conformance/` (`fp32`: `rtol=1e-4, atol=1e-5`).

use burn::prelude::*;
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{Int, TensorData};
use gorgon_config::ModelConfig;

use crate::kernels::GorgonKernelBackend;
use crate::model::GorgonMambaLm;
use crate::optim::cross_entropy_loss;

pub const FP32_RTOL: f64 = 1e-4;
pub const FP32_ATOL: f64 = 1e-5;

/// Assert two f32 slices satisfy `|a - b| <= atol + rtol * |b|`, returning `max_abs_diff`.
pub fn assert_allclose(a: &[f32], b: &[f32], rtol: f64, atol: f64, label: &str) -> f64 {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    let mut max_diff = 0.0f64;
    for (idx, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        let diff = (va as f64 - vb as f64).abs();
        let tol = atol + rtol * (vb as f64).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        assert!(
            diff <= tol,
            "{label}: element {idx} mismatch: a={va}, b={vb}, diff={diff:.3e} > tol={tol:.3e}"
        );
    }
    max_diff
}

/// Verify parallel `forward` matches sequential single-token `step` within fp32 parity bands.
pub fn check_forward_step_parity<B: GorgonKernelBackend>(
    model: &GorgonMambaLm<B>,
    tokens: &[i64],
    batch_size: usize,
    seq_len: usize,
    device: &B::Device,
) -> f64 {
    let tok_t = Tensor::<B, 2, Int>::from_data(
        TensorData::new(tokens.to_vec(), [batch_size, seq_len]),
        device,
    );
    let par_logits = model
        .forward(tok_t, None)
        .into_data()
        .to_vec::<f32>()
        .expect("parallel logits");

    let mut states = model.init_states(batch_size, device);
    let mut seq_logits = Vec::with_capacity(par_logits.len());
    let vocab = model.vocab_size();
    let mut per_batch_steps: Vec<Vec<f32>> = vec![Vec::with_capacity(seq_len * vocab); batch_size];
    for t in 0..seq_len {
        let step_tok: Vec<i64> = (0..batch_size).map(|b| tokens[b * seq_len + t]).collect();
        let step_t =
            Tensor::<B, 1, Int>::from_data(TensorData::new(step_tok, [batch_size]), device);
        let (logits_t, next_states) = model.step(step_t, states);
        states = next_states;
        let vals = logits_t.into_data().to_vec::<f32>().expect("step logits");
        for b in 0..batch_size {
            per_batch_steps[b].extend_from_slice(&vals[b * vocab..(b + 1) * vocab]);
        }
    }
    for row in per_batch_steps {
        seq_logits.extend_from_slice(&row);
    }
    assert_allclose(
        &par_logits,
        &seq_logits,
        FP32_RTOL,
        FP32_ATOL,
        "forward_vs_step",
    )
}

/// Verify strict causality: perturbing tokens at `t >= split` causes `0.0` change at `t < split`.
pub fn check_causality<B: GorgonKernelBackend>(
    model: &GorgonMambaLm<B>,
    tokens: &[i64],
    batch_size: usize,
    seq_len: usize,
    split: usize,
    device: &B::Device,
) {
    let mut perturbed = tokens.to_vec();
    let vocab = model.vocab_size() as i64;
    for b in 0..batch_size {
        for t in split..seq_len {
            let idx = b * seq_len + t;
            perturbed[idx] = (perturbed[idx] + 7) % vocab;
        }
    }

    let t_orig = Tensor::<B, 2, Int>::from_data(
        TensorData::new(tokens.to_vec(), [batch_size, seq_len]),
        device,
    );
    let t_pert =
        Tensor::<B, 2, Int>::from_data(TensorData::new(perturbed, [batch_size, seq_len]), device);

    let y_orig = model
        .forward(t_orig, None)
        .into_data()
        .to_vec::<f32>()
        .expect("orig logits");
    let y_pert = model
        .forward(t_pert, None)
        .into_data()
        .to_vec::<f32>()
        .expect("pert logits");

    let v = model.vocab_size();
    for b in 0..batch_size {
        for t in 0..split {
            let start = (b * seq_len + t) * v;
            for j in 0..v {
                let diff = (y_orig[start + j] - y_pert[start + j]).abs();
                assert_eq!(
                    diff, 0.0,
                    "causality violation at batch={b}, t={t}, v={j}: diff={diff}"
                );
            }
        }
    }
}

/// Verify packed `seg_ids` document boundary isolation: doc 2 logits match standalone doc 2.
pub fn check_doc_boundary_isolation<B: GorgonKernelBackend>(
    model: &GorgonMambaLm<B>,
    doc1: &[i64],
    doc2: &[i64],
    device: &B::Device,
) -> f64 {
    let mut packed = Vec::with_capacity(doc1.len() + doc2.len());
    packed.extend_from_slice(doc1);
    packed.extend_from_slice(doc2);

    let mut seg = vec![0i32; doc1.len()];
    seg.extend(std::iter::repeat_n(1i32, doc2.len()));
    let seg_ids = vec![seg];

    let packed_t = Tensor::<B, 2, Int>::from_data(
        TensorData::new(packed, [1, doc1.len() + doc2.len()]),
        device,
    );
    let packed_logits = model
        .forward(packed_t, Some(&seg_ids))
        .into_data()
        .to_vec::<f32>()
        .expect("packed logits");

    let doc2_t =
        Tensor::<B, 2, Int>::from_data(TensorData::new(doc2.to_vec(), [1, doc2.len()]), device);
    let standalone_logits = model
        .forward(doc2_t, None)
        .into_data()
        .to_vec::<f32>()
        .expect("standalone logits");

    let v = model.vocab_size();
    let offset = doc1.len() * v;
    assert_allclose(
        &packed_logits[offset..],
        &standalone_logits,
        FP32_RTOL,
        FP32_ATOL,
        "doc_boundary_isolation",
    )
}

/// Gradient-flow arbiter: assert every trainable parameter has a finite, non-zero gradient.
pub fn check_gradient_flow_arbiter<B: AutodiffBackend + GorgonKernelBackend>(
    model: &GorgonMambaLm<B>,
    inputs: &[i64],
    targets: &[i64],
    batch_size: usize,
    seq_len: usize,
    device: &B::Device,
) -> f32 {
    let tok_t = Tensor::<B, 2, Int>::from_data(
        TensorData::new(inputs.to_vec(), [batch_size, seq_len]),
        device,
    );
    let logits = model.forward(tok_t, None);
    let loss = cross_entropy_loss(logits, targets, device);
    let loss_val = loss.clone().into_data().to_vec::<f32>().expect("loss")[0];
    assert!(
        loss_val.is_finite(),
        "step-0 loss is not finite: {loss_val}"
    );

    let grads = loss.backward();

    let assert_grad_nonzero = |name: &str, vals: &[f32]| {
        assert!(!vals.is_empty(), "empty grad for {name}");
        let mut max_abs = 0.0f32;
        for &v in vals {
            assert!(v.is_finite(), "non-finite grad in {name}: {v}");
            max_abs = max_abs.max(v.abs());
        }
        assert!(
            max_abs > 0.0,
            "silent zero gradient detected in parameter '{name}'"
        );
    };

    let g_emb = model
        .embedding
        .grad(&grads)
        .expect("embedding grad")
        .into_data()
        .to_vec::<f32>()
        .unwrap();
    assert_grad_nonzero("embedding.weight", &g_emb);

    let g_fn = model
        .final_norm
        .weight
        .grad(&grads)
        .expect("final_norm grad")
        .into_data()
        .to_vec::<f32>()
        .unwrap();
    assert_grad_nonzero("final_norm.weight", &g_fn);

    for (i, layer) in model.layers.iter().enumerate() {
        let checks: Vec<(String, Vec<f32>)> = vec![
            (
                format!("layers.{i}.norm.weight"),
                layer
                    .norm
                    .weight
                    .grad(&grads)
                    .unwrap()
                    .into_data()
                    .to_vec()
                    .unwrap(),
            ),
            (
                format!("layers.{i}.in_proj.weight"),
                layer
                    .in_proj
                    .weight
                    .grad(&grads)
                    .unwrap()
                    .into_data()
                    .to_vec()
                    .unwrap(),
            ),
            (
                format!("layers.{i}.conv.weight"),
                layer
                    .conv_weight
                    .grad(&grads)
                    .unwrap()
                    .into_data()
                    .to_vec()
                    .unwrap(),
            ),
            (
                format!("layers.{i}.conv.bias"),
                layer
                    .conv_bias
                    .grad(&grads)
                    .unwrap()
                    .into_data()
                    .to_vec()
                    .unwrap(),
            ),
            (
                format!("layers.{i}.ssm.x_proj.weight"),
                layer
                    .x_proj
                    .weight
                    .grad(&grads)
                    .unwrap()
                    .into_data()
                    .to_vec()
                    .unwrap(),
            ),
            (
                format!("layers.{i}.ssm.dt_proj.weight"),
                layer
                    .dt_proj
                    .weight
                    .grad(&grads)
                    .unwrap()
                    .into_data()
                    .to_vec()
                    .unwrap(),
            ),
            (
                format!("layers.{i}.ssm.dt_proj.bias"),
                layer
                    .dt_proj
                    .bias
                    .as_ref()
                    .unwrap()
                    .grad(&grads)
                    .unwrap()
                    .into_data()
                    .to_vec()
                    .unwrap(),
            ),
            (
                format!("layers.{i}.ssm.A_log"),
                layer
                    .a_log
                    .grad(&grads)
                    .unwrap()
                    .into_data()
                    .to_vec()
                    .unwrap(),
            ),
            (
                format!("layers.{i}.ssm.D"),
                layer
                    .d_skip
                    .grad(&grads)
                    .unwrap()
                    .into_data()
                    .to_vec()
                    .unwrap(),
            ),
            (
                format!("layers.{i}.out_proj.weight"),
                layer
                    .out_proj
                    .weight
                    .grad(&grads)
                    .unwrap()
                    .into_data()
                    .to_vec()
                    .unwrap(),
            ),
        ];
        for (name, vals) in checks {
            assert_grad_nonzero(&name, &vals);
        }
    }

    loss_val
}

/// Build a tiny toy `ModelConfig` matching `config/toy.yaml` for fast hermetic tests.
pub fn toy_test_config() -> ModelConfig {
    serde_json::from_str(
        r#"{
            "d_model": 64,
            "n_layers": 2,
            "d_state": 16,
            "expand": 2,
            "d_conv": 4,
            "head_dim": 16,
            "dt_rank": "auto",
            "vocab_size": 256,
            "seq_len": 128,
            "tie_embeddings": true,
            "precision": "fp32",
            "chunk_size": 16
        }"#,
    )
    .expect("valid toy config")
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use burn::backend::{Autodiff, NdArray};
    use tempfile::tempdir;

    use super::*;
    use crate::data::{write_synthetic_u16_shard, PackedLoader};
    use crate::optim::{build_adamw, train_step, CosineSchedule};

    type CpuB = NdArray<f32>;
    type CpuAd = Autodiff<NdArray<f32>>;

    #[test]
    fn toy_forward_step_causality_and_doc_boundary_parity() {
        let cfg = toy_test_config();
        let device = Default::default();
        let model = GorgonMambaLm::<CpuB>::init(&cfg, 42, &device);

        // 1. forward == step across multiple chunks (seq_len=24, chunk_size=16)
        let tokens: Vec<i64> = (0..48).map(|i| ((i * 37 + 13) % 256) as i64).collect();
        let max_diff = check_forward_step_parity(&model, &tokens, 2, 24, &device);
        assert!(max_diff < 1e-4, "forward vs step max_diff={max_diff}");

        // 2. strict causality
        check_causality(&model, &tokens, 2, 24, 12, &device);

        // 3. cross-document boundary isolation (spanning chunk boundary at 16)
        let doc1: Vec<i64> = (0..10).map(|i| (i * 11 + 3) % 256).collect();
        let doc2: Vec<i64> = (0..18).map(|i| (i * 19 + 5) % 256).collect();
        let doc_diff = check_doc_boundary_isolation(&model, &doc1, &doc2, &device);
        assert!(doc_diff < 1e-4, "doc boundary max_diff={doc_diff}");
    }

    #[test]
    fn toy_gradient_flow_arbiter_and_step0_health() {
        let cfg = toy_test_config();
        let device = Default::default();
        let model = GorgonMambaLm::<CpuAd>::init(&cfg, 7, &device);

        let inputs: Vec<i64> = (0..64).map(|i| ((i * 29 + 1) % 256) as i64).collect();
        let targets: Vec<i64> = (0..64).map(|i| ((i * 29 + 2) % 256) as i64).collect();

        let loss0 = check_gradient_flow_arbiter(&model, &inputs, &targets, 2, 32, &device);
        let expected = (cfg.vocab_size as f32).ln();
        assert!(
            (loss0 - expected).abs() < 0.5,
            "step-0 loss {loss0} outside ln(V)={expected} ± 0.5"
        );
    }

    #[test]
    fn toy_safetensors_roundtrip_and_loss_descent() {
        let cfg = toy_test_config();
        let device = Default::default();
        let mut model = GorgonMambaLm::<CpuAd>::init(&cfg, 99, &device);

        // Round-trip portable safetensors weights
        let bytes = model.to_safetensors_bytes().expect("serialize");
        let mut reloaded = GorgonMambaLm::<CpuAd>::init(&cfg, 1234, &device);
        reloaded
            .load_safetensors_bytes(&bytes, &device)
            .expect("deserialize");

        let probe = Tensor::<CpuAd, 2, Int>::from_data(
            TensorData::new((0..16i64).collect::<Vec<_>>(), [1, 16]),
            &device,
        );
        let y_a = model
            .forward(probe.clone(), None)
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let y_b = reloaded
            .forward(probe, None)
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert_allclose(&y_a, &y_b, 0.0, 0.0, "safetensors_roundtrip");

        // Train 15 steps on a repeating pattern shard and verify loss decreases cleanly
        let dir = tempdir().unwrap();
        let shard_path = dir.path().join("train.bin");
        write_synthetic_u16_shard(&shard_path, 4096, cfg.vocab_size, 0).unwrap();
        let mut loader = PackedLoader::open(&shard_path, cfg.vocab_size, 32, 4).unwrap();
        let batch = loader.next_batch().unwrap();

        let mut optim = build_adamw(0.01, 0.999).init();
        let sched = CosineSchedule::new(3e-3, 2, 15);
        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for step in 0..15 {
            let lr = sched.lr_at(step);
            let (m_next, loss) = train_step(model, &mut optim, &batch, lr, 1.0, &device);
            model = m_next;
            if step == 0 {
                first_loss = loss;
            }
            last_loss = loss;
        }
        assert!(
            last_loss < first_loss - 0.5,
            "expected clear loss descent: first={first_loss:.4}, last={last_loss:.4}"
        );
    }
}

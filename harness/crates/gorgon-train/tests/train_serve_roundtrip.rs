#![forbid(unsafe_code)]
#![cfg(feature = "cpu")]

use std::fs;

use burn::backend::ndarray::NdArrayDevice;
use burn::backend::{Autodiff, NdArray};
use gorgon_serve::engine::burn_engine::quant::BurnWeightStore;
use gorgon_serve::{BurnDevice, BurnGorgonEngine, Engine};
use gorgon_train::checkpoint::soup_safetensors;
use gorgon_train::data::TokenBatch;
use gorgon_train::hybrid::ActiveModel;
use gorgon_train::optim::{build_fp32_master_adamw, train_step_active_accum};
use gorgon_train::ModelConfig;
use tempfile::tempdir;

type CpuAd = Autodiff<NdArray>;

fn toy_hybrid_config() -> ModelConfig {
    serde_json::from_str(
        r#"{
            "d_model": 32,
            "n_layers": 2,
            "d_state": 8,
            "expand": 2,
            "d_conv": 4,
            "head_dim": 16,
            "vocab_size": 64,
            "seq_len": 8,
            "chunk_size": 4,
            "block_mode": "paired",
            "attn_layers": [1],
            "n_attn_heads": 2,
            "n_kv_heads": 2,
            "attn_qk_norm": true,
            "attn_output_gate": true,
            "rope_base": 10000.0,
            "n_experts": 2,
            "top_k": 1,
            "n_shared_experts": 1,
            "moe_d_ff": 32,
            "use_block_attn_res": true,
            "attn_res_block_size": 2,
            "attn_res_granularity": "sublayer"
        }"#,
    )
    .expect("valid toy hybrid ModelConfig")
}

fn synthetic_batch(vocab_size: i64, seq_len: usize, batch_size: usize, offset: i64) -> TokenBatch {
    let mut inputs = Vec::with_capacity(batch_size * seq_len);
    let mut targets = Vec::with_capacity(batch_size * seq_len);
    for b in 0..batch_size {
        for t in 0..seq_len {
            let tok = ((b * 13 + t * 7) as i64 + offset) % vocab_size;
            let nxt = (tok + 3) % vocab_size;
            inputs.push(tok);
            targets.push(nxt);
        }
    }
    TokenBatch {
        batch_size,
        seq_len,
        inputs,
        targets,
        seg_ids: None,
    }
}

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

fn train_toy_model(
    cfg: &ModelConfig,
    seed: u64,
    offset: i64,
    device: &NdArrayDevice,
) -> ActiveModel<CpuAd> {
    let mut model = ActiveModel::<CpuAd>::try_init(cfg, seed, device).expect("init ActiveModel");
    let mut optim = build_fp32_master_adamw(0.01, 0.999).init();
    for step in 0..2usize {
        let batch = synthetic_batch(
            cfg.vocab_size as i64,
            cfg.seq_len,
            2,
            offset + (step as i64) * 5,
        );
        let (next_model, loss) = train_step_active_accum(
            model,
            &mut optim,
            None,
            None,
            step as f32 / 2.0,
            &[batch],
            3e-4,
            1.0,
            None,
            device,
        );
        assert!(
            loss.is_finite() && loss > 0.0,
            "non-finite train loss: {loss}"
        );
        model = next_model;
    }
    model
}

fn assert_train_vs_serve_parity(
    cfg: &ModelConfig,
    model: &ActiveModel<CpuAd>,
    st_bytes: Vec<u8>,
    prompt: &[u32],
    device: &NdArrayDevice,
    label: &str,
) {
    let input_i64: Vec<i64> = prompt.iter().map(|&t| t as i64).collect();
    let (train_logits_t, _) =
        model.forward_logits_device(&input_i64, 1, prompt.len(), None, &[], device);
    let train_logits: Vec<f32> = train_logits_t
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .expect("train logits f32");

    let store = BurnWeightStore::from_bytes(st_bytes, cfg.quant.clone())
        .expect("parse portable safetensors");
    let mut engine = BurnGorgonEngine::load_from_store(cfg.clone(), &store, BurnDevice::Cpu)
        .expect("load BurnGorgonEngine on CPU");

    let (prefill_logits, _) = engine.prefill(prompt).expect("BurnGorgonEngine prefill");
    let pre_err = max_rel_err(prefill_logits.as_slice(), &train_logits);
    assert!(
        pre_err <= 1e-4,
        "{label}: train forward vs serve prefill rel_err={pre_err:.3e} > 1e-4"
    );

    // Token-by-token step parity against both train forward and serve prefill
    let (first_logits, mut st) = engine.prefill(&prompt[..1]).expect("prefill first token");
    let mut step_logits = first_logits.as_slice().to_vec();
    for &tok in &prompt[1..] {
        let row = engine.step(tok, &mut st).expect("BurnGorgonEngine step");
        step_logits.extend_from_slice(row.as_slice());
    }
    let step_vs_train = max_rel_err(&step_logits, &train_logits);
    assert!(
        step_vs_train <= 1e-4,
        "{label}: train forward vs serve step rel_err={step_vs_train:.3e} > 1e-4"
    );
    let step_vs_prefill = max_rel_err(&step_logits, prefill_logits.as_slice());
    assert!(
        step_vs_prefill <= 1e-4,
        "{label}: serve prefill vs serve step rel_err={step_vs_prefill:.3e} > 1e-4"
    );
}

#[test]
fn trained_and_souped_hybrid_checkpoints_match_burn_gorgon_engine_fp32() {
    let cfg = toy_hybrid_config();
    let device = Default::default();
    let dir = tempdir().unwrap();

    let model_a = train_toy_model(&cfg, 101, 0, &device);
    let model_b = train_toy_model(&cfg, 202, 17, &device);

    let bytes_a = model_a.to_safetensors_bytes(&[]).expect("export model A");
    let bytes_b = model_b.to_safetensors_bytes(&[]).expect("export model B");

    let path_a = dir.path().join("a.safetensors");
    let path_b = dir.path().join("b.safetensors");
    let path_soup = dir.path().join("souped.safetensors");
    fs::write(&path_a, &bytes_a).unwrap();
    fs::write(&path_b, &bytes_b).unwrap();
    fs::write(
        dir.path().join("a.safetensors.config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let prompt = [3u32, 11, 25, 42, 7, 19];

    // 1. Direct trained checkpoint round-trip
    assert_train_vs_serve_parity(&cfg, &model_a, bytes_a, &prompt, &device, "trained_a");

    // 2. Souped checkpoint round-trip
    let report = soup_safetensors(
        &[path_a.clone(), path_b.clone()],
        Some(&[0.4, 0.6]),
        &path_soup,
    )
    .expect("soup_safetensors");
    assert!(report.tensors > 0);
    assert!(dir.path().join("souped.safetensors.config.json").exists());

    let souped_bytes = fs::read(&path_soup).unwrap();
    let mut souped_model = ActiveModel::<CpuAd>::try_init(&cfg, 999, &device).unwrap();
    souped_model
        .load_safetensors_bytes(&souped_bytes, &device)
        .expect("reload souped checkpoint into ActiveModel");

    assert_train_vs_serve_parity(
        &cfg,
        &souped_model,
        souped_bytes,
        &prompt,
        &device,
        "souped_0.4_0.6",
    );
}

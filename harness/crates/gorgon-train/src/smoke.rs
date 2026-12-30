//! M4 smoke gate (resume exactness, val perplexity, SIGTERM drain) and `gorgon-serve` interop.

use std::path::Path;

use burn::prelude::*;
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{Int, TensorData};
use gorgon_config::ModelConfig;

use crate::checkpoint::{CheckpointStore, PreemptionSignal};
use crate::data::PackedLoader;
use crate::kernels::GorgonKernelBackend;
use crate::model::GorgonMambaLm;
use crate::optim::{build_fp32_master_adamw, cross_entropy_loss, train_step, CosineSchedule};
use crate::Result;

/// Evaluate mean cross-entropy loss and perplexity `(loss, ppl)` over up to `max_batches`.
pub fn evaluate_val_perplexity<B: GorgonKernelBackend>(
    model: &GorgonMambaLm<B>,
    loader: &mut PackedLoader,
    max_batches: usize,
    device: &B::Device,
) -> Result<(f32, f32)> {
    let mut sum_loss = 0.0f64;
    let mut count = 0usize;
    for _ in 0..max_batches.max(1) {
        let batch = loader.next_batch()?;
        let inputs = Tensor::<B, 2, Int>::from_data(
            TensorData::new(batch.inputs, [batch.batch_size, batch.seq_len]),
            device,
        );
        let logits = model.forward(inputs, None);
        let loss = cross_entropy_loss(logits, &batch.targets, device);
        let val = loss
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("scalar f32 val loss")[0];
        sum_loss += val as f64;
        count += 1;
    }
    let mean_loss = (sum_loss / count.max(1) as f64) as f32;
    let ppl = mean_loss.exp();
    Ok((mean_loss, ppl))
}

/// Summary report emitted by [`run_m4_smoke_gate`].
#[derive(Debug, Clone)]
pub struct SmokeReport {
    pub steps: usize,
    pub split_step: usize,
    pub max_resume_diff: f64,
    pub max_preempt_diff: f64,
    pub val_loss: f32,
    pub val_ppl: f32,
}

/// Run Gorgon's M4 smoke gate in pure Rust:
/// 1. Uninterrupted `steps` reference trajectory.
/// 2. Kill-at-`steps/2` + `CheckpointStore` reload + resume-to-`steps` (`max_diff <= atol`).
/// 3. Simulated `SIGTERM` preemption drain mid-run + reload + finish (`max_diff <= atol`).
/// 4. Validation perplexity evaluation on `val_shard`.
#[allow(clippy::too_many_arguments)]
pub fn run_m4_smoke_gate<B: AutodiffBackend + GorgonKernelBackend>(
    cfg: &ModelConfig,
    train_shard: &Path,
    val_shard: &Path,
    ckpt_root: &Path,
    steps: usize,
    batch_size: usize,
    atol: f64,
    seed: u64,
    device: &B::Device,
) -> Result<SmokeReport> {
    let split = (steps / 2).max(1);
    let sched = CosineSchedule::new(3e-4, (steps / 6).max(1), steps);

    // 1. Reference uninterrupted run
    let mut ref_losses = Vec::with_capacity(steps);
    let mut model = GorgonMambaLm::<B>::init(cfg, seed, device);
    let mut optim = build_fp32_master_adamw(0.01, 0.999).init();
    let mut loader = PackedLoader::open(train_shard, cfg.vocab_size, cfg.seq_len, batch_size)?;
    for s in 0..steps {
        let batch = loader.next_batch()?;
        let (m_next, loss) = train_step(model, &mut optim, &batch, sched.lr_at(s), 1.0, device);
        model = m_next;
        ref_losses.push(loss);
    }

    // 2. Interrupted run: train 0..split -> save -> drop -> reload -> train split..steps
    let resume_dir = ckpt_root.join("resume-gate");
    let mut store = CheckpointStore::open(&resume_dir)?;
    {
        let mut m = GorgonMambaLm::<B>::init(cfg, seed, device);
        let mut o = build_fp32_master_adamw(0.01, 0.999).init();
        let mut l = PackedLoader::open(train_shard, cfg.vocab_size, cfg.seq_len, batch_size)?;
        let mut tokens_seen = 0u64;
        for s in 0..split {
            let batch = l.next_batch()?;
            let (m_next, _) = train_step(m, &mut o, &batch, sched.lr_at(s), 1.0, device);
            m = m_next;
            tokens_seen += (batch.batch_size * batch.seq_len) as u64;
        }
        store.save(&m, cfg, &o, split, tokens_seen, l.state())?;
    }

    let mut m_res = GorgonMambaLm::<B>::init(cfg, seed + 999, device);
    let o_res = build_fp32_master_adamw(0.01, 0.999).init();
    let (mut o_res, meta) = store
        .load_latest(&mut m_res, o_res, device)?
        .expect("checkpoint just saved");
    assert_eq!(meta.step, split);

    let mut l_res = PackedLoader::open(train_shard, cfg.vocab_size, cfg.seq_len, batch_size)?;
    l_res.load_state(&meta.stream_state);

    let mut max_resume_diff = 0.0f64;
    for (s, &ref_loss) in ref_losses.iter().enumerate().skip(meta.step) {
        let batch = l_res.next_batch()?;
        let (m_next, loss) = train_step(m_res, &mut o_res, &batch, sched.lr_at(s), 1.0, device);
        m_res = m_next;
        let diff = (loss as f64 - ref_loss as f64).abs();
        max_resume_diff = max_resume_diff.max(diff);
        assert!(
            diff <= atol,
            "resume mismatch at step {s}: ref={ref_loss:.6}, res={loss:.6}, diff={diff:.3e} > {atol:.3e}"
        );
    }

    // 3. Simulated SIGTERM preemption drain at step `preempt_at`
    let preempt_at = (split / 2).max(1);
    let preempt_dir = ckpt_root.join("preempt-gate");
    let mut p_store = CheckpointStore::open(&preempt_dir)?;
    let signal = PreemptionSignal::new();
    {
        let mut m = GorgonMambaLm::<B>::init(cfg, seed, device);
        let mut o = build_fp32_master_adamw(0.01, 0.999).init();
        let mut l = PackedLoader::open(train_shard, cfg.vocab_size, cfg.seq_len, batch_size)?;
        let mut tokens_seen = 0u64;
        for s in 0..steps {
            let batch = l.next_batch()?;
            let (m_next, _) = train_step(m, &mut o, &batch, sched.lr_at(s), 1.0, device);
            m = m_next;
            tokens_seen += (batch.batch_size * batch.seq_len) as u64;
            if s + 1 == preempt_at {
                signal.trigger();
            }
            if signal.is_triggered() {
                p_store.save(&m, cfg, &o, s + 1, tokens_seen, l.state())?;
                break;
            }
        }
    }

    let mut m_p = GorgonMambaLm::<B>::init(cfg, seed + 777, device);
    let o_p = build_fp32_master_adamw(0.01, 0.999).init();
    let (mut o_p, p_meta) = p_store
        .load_latest(&mut m_p, o_p, device)?
        .expect("preemption checkpoint saved");
    assert_eq!(p_meta.step, preempt_at);

    let mut l_p = PackedLoader::open(train_shard, cfg.vocab_size, cfg.seq_len, batch_size)?;
    l_p.load_state(&p_meta.stream_state);

    let mut max_preempt_diff = 0.0f64;
    for (s, &ref_loss) in ref_losses.iter().enumerate().skip(p_meta.step) {
        let batch = l_p.next_batch()?;
        let (m_next, loss) = train_step(m_p, &mut o_p, &batch, sched.lr_at(s), 1.0, device);
        m_p = m_next;
        let diff = (loss as f64 - ref_loss as f64).abs();
        max_preempt_diff = max_preempt_diff.max(diff);
        assert!(
            diff <= atol,
            "preemption resume mismatch at step {s}: ref={ref_loss:.6}, res={loss:.6}, diff={diff:.3e} > {atol:.3e}"
        );
    }

    // 4. Val perplexity evaluation
    let mut val_loader = PackedLoader::open(val_shard, cfg.vocab_size, cfg.seq_len, batch_size)?;
    let (val_loss, val_ppl) = evaluate_val_perplexity(&m_res, &mut val_loader, 2, device)?;
    assert!(
        val_loss.is_finite() && val_ppl.is_finite(),
        "non-finite val eval: loss={val_loss}, ppl={val_ppl}"
    );

    Ok(SmokeReport {
        steps,
        split_step: split,
        max_resume_diff,
        max_preempt_diff,
        val_loss,
        val_ppl,
    })
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use burn::backend::{Autodiff, NdArray};
    use tempfile::tempdir;

    use super::*;
    use crate::conformance::{assert_allclose, toy_test_config, FP32_ATOL, FP32_RTOL};
    use crate::data::write_synthetic_u16_shard;

    type CpuAd = Autodiff<NdArray<f32>>;

    #[test]
    fn m4_smoke_gate_resume_exactness_and_preemption_drain() {
        let mut cfg = toy_test_config();
        cfg.seq_len = 32;
        let dir = tempdir().unwrap();
        let train_bin = dir.path().join("train.bin");
        let val_bin = dir.path().join("val.bin");
        write_synthetic_u16_shard(&train_bin, 4096, cfg.vocab_size, 1).unwrap();
        write_synthetic_u16_shard(&val_bin, 1024, cfg.vocab_size, 2).unwrap();

        let device = Default::default();
        let report = run_m4_smoke_gate::<CpuAd>(
            &cfg,
            &train_bin,
            &val_bin,
            &dir.path().join("ckpts"),
            8,
            2,
            1e-4,
            0,
            &device,
        )
        .expect("M4 smoke gate passed");

        assert!(
            report.max_resume_diff <= 1e-4,
            "resume diff={}",
            report.max_resume_diff
        );
        assert!(
            report.max_preempt_diff <= 1e-4,
            "preempt diff={}",
            report.max_preempt_diff
        );
        assert!(report.val_ppl > 1.0 && report.val_ppl.is_finite());
    }

    #[test]
    fn train_checkpoint_loads_directly_into_gorgon_serve_with_fp32_parity() {
        use candle_core::Device as CandleDevice;
        use gorgon_serve::engine::{CandleGorgonEngine, Engine};

        let mut cfg = toy_test_config();
        cfg.seq_len = 32;
        let dir = tempdir().unwrap();
        let train_bin = dir.path().join("train.bin");
        write_synthetic_u16_shard(&train_bin, 2048, cfg.vocab_size, 7).unwrap();

        let device = Default::default();
        let mut model = GorgonMambaLm::<CpuAd>::init(&cfg, 11, &device);
        let mut optim = build_fp32_master_adamw(0.01, 0.999).init();
        let mut loader = PackedLoader::open(&train_bin, cfg.vocab_size, cfg.seq_len, 2).unwrap();

        // Train 3 steps, then commit via CheckpointStore
        for s in 0..3 {
            let batch = loader.next_batch().unwrap();
            let (m_next, _) = train_step(model, &mut optim, &batch, 3e-4, 1.0, &device);
            model = m_next;
            let _ = s;
        }
        let mut store = CheckpointStore::open(dir.path().join("ckpt")).unwrap();
        store
            .save(&model, &cfg, &optim, 3, 192, loader.state())
            .unwrap();
        let weights_path = store.latest_weights_path().unwrap().expect("LATEST exists");

        // Load directly into gorgon-serve's CandleGorgonEngine (auto-detects .config.json)
        let mut serve_engine =
            CandleGorgonEngine::load_from_files(&weights_path, None, CandleDevice::Cpu)
                .expect("gorgon-serve loads gorgon-train checkpoint");

        // Compare Burn forward logits vs Candle prefill + step decode logits
        let prompt_u32: Vec<u32> = (0..12u32).map(|i| (i * 17 + 5) % 256).collect();
        let next_tok_u32: u32 = 42;

        let mut full_i64: Vec<i64> = prompt_u32.iter().map(|&t| t as i64).collect();
        full_i64.push(next_tok_u32 as i64);
        let burn_toks =
            Tensor::<CpuAd, 2, Int>::from_data(TensorData::new(full_i64, [1, 13]), &device);
        let burn_logits = model
            .forward(burn_toks, None)
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let v = cfg.vocab_size;
        let burn_prefill_all = &burn_logits[0..12 * v];
        let burn_after_step = &burn_logits[12 * v..13 * v];

        let (serve_prefill_t, mut state) = serve_engine.prefill(&prompt_u32).unwrap();
        let serve_prefill_all = serve_prefill_t
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let serve_step_t = serve_engine.step(next_tok_u32, &mut state).unwrap();
        let serve_step_logits = serve_step_t
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        assert_allclose(
            burn_prefill_all,
            &serve_prefill_all,
            FP32_RTOL,
            FP32_ATOL,
            "burn_train_vs_candle_serve_prefill",
        );
        assert_allclose(
            burn_after_step,
            &serve_step_logits,
            FP32_RTOL,
            FP32_ATOL,
            "burn_train_vs_candle_serve_step",
        );
    }
}

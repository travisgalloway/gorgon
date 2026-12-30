//! Local throughput & cold-start benchmark harness (`gorgon-train bench`)
//! and Apple Silicon Metal (`Wgpu`) parity tests.

use std::path::Path;
use std::time::Instant;

use burn::tensor::backend::AutodiffBackend;
use gorgon_config::ModelConfig;

use crate::data::PackedLoader;
use crate::hybrid::ActiveModel;
use crate::kernels::GorgonKernelBackend;
use crate::muon::{BalanceMode, MoEBalancer, MuonConfig, MuonGroup};
use crate::optim::{build_fp32_master_adamw, train_step_active_accum, CosineSchedule};
use crate::Result;

/// Summary metrics emitted by [`run_benchmark`].
#[derive(Debug, Clone)]
pub struct BenchReport {
    pub backend: String,
    pub warmup_steps: usize,
    pub bench_steps: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub first_step_ms: f64,
    pub mean_step_ms: f64,
    pub tokens_per_sec: f64,
    pub first_loss: f32,
    pub last_loss: f32,
}

/// Run a deterministic training microbenchmark measuring cold-start step latency,
/// steady-state `ms/step`, and `tokens/sec`.
#[allow(clippy::too_many_arguments)]
pub fn run_benchmark<B: AutodiffBackend + GorgonKernelBackend>(
    backend_name: &str,
    cfg: &ModelConfig,
    shard: &Path,
    warmup_steps: usize,
    bench_steps: usize,
    batch_size: usize,
    seed: u64,
    device: &B::Device,
) -> Result<BenchReport> {
    let total_steps = warmup_steps + bench_steps.max(1);
    let mut model = ActiveModel::<B>::init(cfg, seed, device);
    let mut optim = build_fp32_master_adamw(0.01, 0.999).init();
    let mut muon = if model.is_hybrid() {
        Some(MuonGroup::<B::InnerBackend>::new(MuonConfig::default()))
    } else {
        None
    };
    let mut balancers: Option<Vec<MoEBalancer>> = if model.is_hybrid() && cfg.n_experts > 1 {
        Some(
            (0..cfg.n_layers)
                .map(|_| MoEBalancer::new(cfg.n_experts, 1e-3, 0.1, BalanceMode::Id))
                .collect(),
        )
    } else {
        None
    };
    let mut loader = PackedLoader::open(shard, cfg.vocab_size, cfg.seq_len, batch_size)?;
    let sched = CosineSchedule::new(3e-4, (total_steps / 6).max(1), total_steps);

    let mut first_step_ms = 0.0f64;
    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;

    let chunk_ce = (cfg.vocab_size >= 8192).then_some(1024);

    for s in 0..warmup_steps {
        let batch = loader.next_batch()?;
        let t0 = Instant::now();
        let progress = s as f32 / total_steps.max(1) as f32;
        let (m_next, loss) = train_step_active_accum(
            model,
            &mut optim,
            muon.as_mut(),
            balancers.as_deref_mut(),
            progress,
            std::slice::from_ref(&batch),
            sched.lr_at(s),
            1.0,
            chunk_ce,
            device,
        );
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
        model = m_next;
        assert!(
            loss.is_finite(),
            "non-finite warmup loss at step {s}: {loss}"
        );
        if s == 0 {
            first_step_ms = dt_ms;
            first_loss = loss;
        }
        last_loss = loss;
    }

    let t_bench = Instant::now();
    for s in warmup_steps..total_steps {
        let batch = loader.next_batch()?;
        let t0 = Instant::now();
        let progress = s as f32 / total_steps.max(1) as f32;
        let (m_next, loss) = train_step_active_accum(
            model,
            &mut optim,
            muon.as_mut(),
            balancers.as_deref_mut(),
            progress,
            std::slice::from_ref(&batch),
            sched.lr_at(s),
            1.0,
            chunk_ce,
            device,
        );
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
        model = m_next;
        assert!(
            loss.is_finite(),
            "non-finite bench loss at step {s}: {loss}"
        );
        if warmup_steps == 0 && s == 0 {
            first_step_ms = dt_ms;
            first_loss = loss;
        }
        last_loss = loss;
    }
    let elapsed_s = t_bench.elapsed().as_secs_f64();
    let n_bench = bench_steps.max(1);
    let mean_step_ms = (elapsed_s * 1e3) / n_bench as f64;
    let total_tokens = (n_bench * batch_size * cfg.seq_len) as f64;
    let tokens_per_sec = total_tokens / elapsed_s.max(1e-9);

    Ok(BenchReport {
        backend: backend_name.to_string(),
        warmup_steps,
        bench_steps: n_bench,
        batch_size,
        seq_len: cfg.seq_len,
        first_step_ms,
        mean_step_ms,
        tokens_per_sec,
        first_loss,
        last_loss,
    })
}

#[cfg(all(test, feature = "metal"))]
mod metal_tests {
    use burn::backend::autodiff::checkpoint::strategy::BalancedCheckpointing;
    use burn::backend::wgpu::WgpuDevice;
    use burn::backend::{Autodiff, NdArray, Wgpu};
    use burn::tensor::{Int, Tensor, TensorData};

    use crate::conformance::{
        assert_allclose, check_forward_step_parity, check_gradient_flow_arbiter, toy_test_config,
        FP32_ATOL, FP32_RTOL,
    };
    use crate::model::GorgonMambaLm;

    type CpuB = NdArray<f32>;
    type MetalB = Wgpu<f32, i32>;
    type MetalAd = Autodiff<MetalB>;
    type MetalAdCkpt = Autodiff<MetalB, BalancedCheckpointing>;

    #[test]
    fn metal_forward_step_and_cpu_parity_plus_grad_arbiter() {
        let cfg = toy_test_config();
        let cpu_dev = Default::default();
        let metal_dev = WgpuDevice::DefaultDevice;

        // Share identical weights between CPU and Apple Silicon Metal via safetensors
        let cpu_model = GorgonMambaLm::<CpuB>::init(&cfg, 42, &cpu_dev);
        let bytes = cpu_model.to_safetensors_bytes().expect("serialize");

        let mut metal_model = GorgonMambaLm::<MetalAd>::init(&cfg, 0, &metal_dev);
        metal_model
            .load_safetensors_bytes(&bytes, &metal_dev)
            .expect("load on metal");

        let tokens: Vec<i64> = (0..48).map(|i| ((i * 37 + 13) % 256) as i64).collect();
        let cpu_tok =
            Tensor::<CpuB, 2, Int>::from_data(TensorData::new(tokens.clone(), [2, 24]), &cpu_dev);
        let metal_tok = Tensor::<MetalAd, 2, Int>::from_data(
            TensorData::new(tokens.clone(), [2, 24]),
            &metal_dev,
        );

        let y_cpu = cpu_model
            .forward(cpu_tok, None)
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let y_metal = metal_model
            .forward(metal_tok, None)
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert_allclose(
            &y_cpu,
            &y_metal,
            FP32_RTOL,
            FP32_ATOL,
            "cpu_vs_metal_forward",
        );

        // forward == step on Metal
        let step_diff = check_forward_step_parity(&metal_model, &tokens, 2, 24, &metal_dev);
        assert!(step_diff < 1e-4, "metal forward==step diff={step_diff}");

        // Gradient-flow arbiter on Metal with BalancedCheckpointing enabled
        let mut metal_ckpt = GorgonMambaLm::<MetalAdCkpt>::init(&cfg, 0, &metal_dev);
        metal_ckpt
            .load_safetensors_bytes(&bytes, &metal_dev)
            .expect("load on metal ckpt");
        let targets: Vec<i64> = tokens.iter().map(|&t| (t + 1) % 256).collect();
        let loss0 = check_gradient_flow_arbiter(&metal_ckpt, &tokens, &targets, 2, 24, &metal_dev);
        assert!(loss0.is_finite());
    }

    #[test]
    fn metal_f16_fp32_master_adamw_prevents_underflow_and_preserves_ckpt_precision() {
        use burn::module::ParamId;
        use burn::optim::SimpleOptimizer;
        use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder, Recorder};
        use burn::tensor::DType;
        use tempfile::tempdir;

        use crate::muon::{MuonConfig, MuonGroup};
        use crate::optim::{build_adamw, build_fp32_master_adamw, Fp32MasterAdamWState};

        // Use explicit DType::F16 tensors on MetalB (`Wgpu<f32, i32>`) so this test runs
        // safely in parallel with fp32 Metal tests without colliding on Wgpu's default fusion server.
        let dev = WgpuDevice::DefaultDevice;

        // With w=1.0 in f16, 1 ULP is 2^-10 = 9.765625e-4, so half-ULP is ~4.88e-4.
        // A step size of lr=1e-4 (< half-ULP) stalls naive f16 AdamW at 1.0 forever,
        // whereas Fp32MasterAdamW accumulates in f32 and updates the f16 compute weight.
        let mut w_naive = Tensor::<MetalB, 1>::from_data(
            TensorData::new(vec![1.0f32; 4], [4]),
            (&dev, DType::F16),
        );
        let mut w_master = w_naive.clone();
        let grad = Tensor::<MetalB, 1>::from_data(
            TensorData::new(vec![1.0f32; 4], [4]),
            (&dev, DType::F16),
        );
        assert_eq!(w_naive.dtype(), DType::F16);
        assert_eq!(grad.dtype(), DType::F16);

        let naive_opt = build_adamw(0.0, 0.999).build();
        let master_opt = build_fp32_master_adamw(0.0, 0.999).build();
        let mut naive_state = None;
        let mut master_state = None;

        for _ in 0..50 {
            let (wn, sn) = SimpleOptimizer::<MetalB>::step(
                &naive_opt,
                1e-4,
                w_naive,
                grad.clone(),
                naive_state,
            );
            w_naive = wn;
            naive_state = sn;

            let (wm, sm) = SimpleOptimizer::<MetalB>::step(
                &master_opt,
                1e-4,
                w_master,
                grad.clone(),
                master_state,
            );
            w_master = wm;
            master_state = sm;
        }
        assert_eq!(w_master.dtype(), DType::F16);

        let naive_val = w_naive
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap()[0];
        let master_val = w_master
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap()[0];

        assert!(
            (naive_val - 1.0).abs() < 1e-6,
            "expected naive f16 AdamW to stall at 1.0, got {naive_val}"
        );
        assert!(
            (master_val - 0.995).abs() < 1.5e-3,
            "expected Fp32MasterAdamW to descend to ~0.995, got {master_val}"
        );

        // Verify NamedMpkFileRecorder preserves full f32 precision of master_weight & moments
        let st = master_state.expect("master state present");
        let orig_master_f32 = st
            .master_weight
            .as_ref()
            .expect("master weight allocated on f16")
            .0
            .clone()
            .into_data()
            .to_vec::<f32>()
            .unwrap()[0];

        let dir = tempdir().unwrap();
        let stem = dir.path().join("fp32_master_opt");
        let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();
        recorder.record(st, stem.clone()).unwrap();
        let loaded: Fp32MasterAdamWState<MetalB, 1> = recorder.load(stem, &dev).unwrap();
        let loaded_mw = loaded
            .master_weight
            .expect("reloaded master weight present")
            .0;
        assert_eq!(loaded_mw.dtype(), DType::F32);
        assert_eq!(loaded.moment_1.0.dtype(), DType::F32);
        assert_eq!(loaded.moment_2.0.dtype(), DType::F32);
        let reloaded_f32 = loaded_mw.into_data().to_vec::<f32>().unwrap()[0];
        assert!(
            (orig_master_f32 - reloaded_f32).abs() < 1e-7,
            "f32 master weight truncated on reload: orig={orig_master_f32}, reloaded={reloaded_f32}"
        );

        // Verify MuonGroup on f16 preserves f32 master weights and makes progress at small lr
        let mut muon = MuonGroup::<MetalB>::new(MuonConfig {
            weight_decay: 0.0,
            ..MuonConfig::default()
        });
        let pid = ParamId::new();
        let mut w2 = Tensor::<MetalB, 2>::from_data(
            TensorData::new(vec![1.0f32; 16], [4, 4]),
            (&dev, DType::F16),
        );
        let g2 = Tensor::<MetalB, 2>::from_data(
            TensorData::new(
                (0..16)
                    .map(|i| if i % 5 == 0 { 1.0f32 } else { 0.1f32 })
                    .collect(),
                [4, 4],
            ),
            (&dev, DType::F16),
        );
        for _ in 0..40 {
            w2 = muon.step_2d(pid, w2, g2.clone(), 1e-4);
        }
        assert_eq!(w2.dtype(), DType::F16);
        let w2_vals = w2.into_data().convert::<f32>().to_vec::<f32>().unwrap();
        assert!(w2_vals.iter().all(|v| v.is_finite()));
        assert!(
            w2_vals.iter().any(|&v| (v - 1.0).abs() > 5e-4),
            "expected f16 MuonGroup with f32 master weights to move beyond 1.0, got {w2_vals:?}"
        );
    }
}

//! Local throughput & cold-start benchmark harness (`gorgon-train bench`)
//! and Apple Silicon Metal (`Wgpu`) parity tests.

use std::path::Path;
use std::time::Instant;

use burn::tensor::backend::AutodiffBackend;
use gorgon_config::ModelConfig;

use crate::data::PackedLoader;
use crate::kernels::GorgonKernelBackend;
use crate::model::GorgonMambaLm;
use crate::optim::{build_adamw, train_step, CosineSchedule};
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
    let mut model = GorgonMambaLm::<B>::init(cfg, seed, device);
    let mut optim = build_adamw(0.01, 0.999).init();
    let mut loader = PackedLoader::open(shard, cfg.vocab_size, cfg.seq_len, batch_size)?;
    let sched = CosineSchedule::new(3e-4, (total_steps / 6).max(1), total_steps);

    let mut first_step_ms = 0.0f64;
    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;

    for s in 0..warmup_steps {
        let batch = loader.next_batch()?;
        let t0 = Instant::now();
        let (m_next, loss) = train_step(model, &mut optim, &batch, sched.lr_at(s), 1.0, device);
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
        let (m_next, loss) = train_step(model, &mut optim, &batch, sched.lr_at(s), 1.0, device);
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
}

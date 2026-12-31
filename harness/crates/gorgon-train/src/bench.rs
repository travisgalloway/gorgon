//! Local throughput & cold-start benchmark harness (`gorgon-train bench`)
//! and Apple Silicon Metal (`Wgpu`) parity tests.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use burn::tensor::backend::AutodiffBackend;
use gorgon_config::ModelConfig;
use serde::{Deserialize, Serialize};

use crate::data::PackedLoader;
use crate::dist::{BucketPlan, CollectiveBackend, LocalProcessGroup, RankHandle};
use crate::hybrid::ActiveModel;
use crate::kernels::GorgonKernelBackend;
use crate::muon::{BalanceMode, MoEBalancer, MuonConfig, MuonGroup};
use crate::optim::{
    build_fp32_master_adamw, train_step_active_accum, train_step_active_unified, CosineSchedule,
    MtpStepOptions, StepTiming,
};
use crate::{Result, TrainError};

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

/// Configuration for [`run_ddp_benchmark`] (`gorgon-train bench`).
#[derive(Debug, Clone)]
pub struct DdpBenchConfig {
    pub backend: String,
    pub precision: String,
    pub comm_backend: String,
    pub world_size: usize,
    pub grad_accum: usize,
    pub bucket_mb: usize,
    pub warmup_steps: usize,
    pub bench_steps: usize,
    pub batch_size: usize,
    pub seed: u64,
    pub verify_parity: bool,
}

/// Synchronized multi-GPU / multi-rank DDP benchmark report emitted by [`run_ddp_benchmark`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DdpBenchReport {
    pub backend: String,
    pub comm_backend: String,
    pub precision: String,
    pub world_size: usize,
    pub grad_accum: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub bucket_mb: usize,
    pub warmup_steps: usize,
    pub bench_steps: usize,
    // Latency (ms)
    pub first_step_ms: f64,
    pub mean_step_ms: f64,
    pub p50_step_ms: f64,
    pub p95_step_ms: f64,
    // Per-stage breakdown (mean ms)
    pub fwd_bwd_ms: f64,
    pub pack_ms: f64,
    pub comm_ms: f64,
    pub unpack_ms: f64,
    pub opt_ms: f64,
    pub comm_overhead_pct: f64,
    // Throughput & Bus Bandwidth
    pub global_tokens_per_sec: f64,
    pub per_gpu_tokens_per_sec: f64,
    pub grad_bytes: u64,
    pub algbw_gbps: f64,
    pub busbw_gbps: f64,
    // Convergence & Parity
    pub first_loss: f32,
    pub last_loss: f32,
    pub parity_max_loss_diff: Option<f32>,
    pub parity_passed: Option<bool>,
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

struct RankBenchResult {
    first_step_ms: f64,
    step_times_ms: Vec<f64>,
    timings: Vec<StepTiming>,
    losses: Vec<f32>,
    bench_elapsed_s: f64,
    grad_bytes: u64,
}

/// Run a synchronized single-device or multi-rank DDP benchmark with per-stage timing
/// breakdown (`fwd_bwd`, `pack`, `comm`, `unpack`, `opt`), `algbw`/`busbw` GB/s, and
/// optional 1-rank `grad_accum * world_size` parity verification.
pub fn run_ddp_benchmark<B, FDev, FComm>(
    cfg: &ModelConfig,
    shard: &Path,
    bench_cfg: &DdpBenchConfig,
    make_device: FDev,
    make_comm: FComm,
) -> Result<DdpBenchReport>
where
    B: AutodiffBackend + GorgonKernelBackend,
    FDev: Fn(usize) -> B::Device + Send + Sync,
    FComm: Fn(RankHandle) -> Arc<dyn CollectiveBackend<B::InnerBackend>> + Send + Sync,
{
    if bench_cfg.world_size == 0 {
        return Err(TrainError::Invalid("world_size must be >= 1".into()));
    }
    if bench_cfg.grad_accum == 0 {
        return Err(TrainError::Invalid("grad_accum must be >= 1".into()));
    }
    if bench_cfg.batch_size == 0 {
        return Err(TrainError::Invalid("batch_size must be >= 1".into()));
    }

    let world_size = bench_cfg.world_size;
    let grad_accum = bench_cfg.grad_accum;
    let warmup_steps = bench_cfg.warmup_steps;
    let bench_steps = bench_cfg.bench_steps.max(1);
    let total_steps = warmup_steps + bench_steps;
    let chunk_ce = (cfg.vocab_size >= 8192).then_some(1024);

    let run_rank = |rank: usize,
                    comm: Option<Arc<dyn CollectiveBackend<B::InnerBackend>>>|
     -> Result<RankBenchResult> {
        let device = make_device(rank);
        let mut model = ActiveModel::<B>::init(cfg, bench_cfg.seed, &device);
        let plan = BucketPlan::for_pretrain(&model, bench_cfg.bucket_mb, false);
        let grad_bytes = plan.total_grad_bytes;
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
        let mut loader =
            PackedLoader::open(shard, cfg.vocab_size, cfg.seq_len, bench_cfg.batch_size)?;
        if world_size > 1 {
            loader = loader.with_dp_sharding(rank, world_size)?;
        }
        let sched = CosineSchedule::new(3e-4, (total_steps / 6).max(1), total_steps);

        // Synchronize all ranks after init so any init failure (e.g., bad shard/OOM)
        // aborts peers via LocalProcessGroup before any rank enters NCCL comm_init_rank.
        if let Some(ref c) = comm {
            c.barrier()?;
        }

        let mut first_step_ms = 0.0f64;
        let mut losses = Vec::with_capacity(total_steps);

        for s in 0..warmup_steps {
            let mut batches = Vec::with_capacity(grad_accum);
            for _ in 0..grad_accum {
                batches.push(loader.next_batch()?);
            }
            let t0 = Instant::now();
            let progress = s as f32 / total_steps.max(1) as f32;
            let (m_next, loss, _) = train_step_active_unified(
                model,
                &mut optim,
                muon.as_mut(),
                balancers.as_deref_mut(),
                progress,
                &batches,
                sched.lr_at(s),
                1.0,
                chunk_ce,
                MtpStepOptions::default(),
                comm.as_deref(),
                Some(&plan),
                true,
                &device,
            )?;
            let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
            model = m_next;
            if !loss.is_finite() {
                return Err(TrainError::Invalid(format!(
                    "non-finite warmup loss at step {s} (rank {rank}): {loss}"
                )));
            }
            if s == 0 {
                first_step_ms = dt_ms;
            }
            losses.push(loss);
        }

        if let Some(ref c) = comm {
            c.barrier()?;
        }
        let t_bench = Instant::now();
        let mut step_times_ms = Vec::with_capacity(bench_steps);
        let mut timings = Vec::with_capacity(bench_steps);

        for s in warmup_steps..total_steps {
            let mut batches = Vec::with_capacity(grad_accum);
            for _ in 0..grad_accum {
                batches.push(loader.next_batch()?);
            }
            let t0 = Instant::now();
            let progress = s as f32 / total_steps.max(1) as f32;
            let (m_next, loss, timing) = train_step_active_unified(
                model,
                &mut optim,
                muon.as_mut(),
                balancers.as_deref_mut(),
                progress,
                &batches,
                sched.lr_at(s),
                1.0,
                chunk_ce,
                MtpStepOptions::default(),
                comm.as_deref(),
                Some(&plan),
                true,
                &device,
            )?;
            let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
            model = m_next;
            if !loss.is_finite() {
                return Err(TrainError::Invalid(format!(
                    "non-finite bench loss at step {s} (rank {rank}): {loss}"
                )));
            }
            if warmup_steps == 0 && s == 0 {
                first_step_ms = dt_ms;
            }
            step_times_ms.push(dt_ms);
            timings.push(timing);
            losses.push(loss);
        }
        if let Some(ref c) = comm {
            c.barrier()?;
        }
        let bench_elapsed_s = t_bench.elapsed().as_secs_f64();

        Ok(RankBenchResult {
            first_step_ms,
            step_times_ms,
            timings,
            losses,
            bench_elapsed_s,
            grad_bytes,
        })
    };

    let rank0 = if world_size == 1 {
        run_rank(0, None)?
    } else {
        let handles = LocalProcessGroup::spawn(world_size)?;
        let mut results: Vec<Result<RankBenchResult>> = std::thread::scope(|scope| {
            let mut joins = Vec::with_capacity(world_size);
            for h in handles {
                let r = h.rank();
                let abort_handle = h.clone();
                let comm = make_comm(h);
                let run_fn = &run_rank;
                joins.push(scope.spawn(move || {
                    let res = run_fn(r, Some(comm));
                    if res.is_err() {
                        abort_handle.abort();
                    }
                    res
                }));
            }
            joins
                .into_iter()
                .map(|j| {
                    j.join()
                        .map_err(|_| TrainError::Invalid("DDP bench worker thread panicked".into()))
                        .and_then(|res| res)
                })
                .collect()
        });
        // Propagate any rank error before taking rank 0 metrics.
        let mut r0 = None;
        for (idx, res) in results.drain(..).enumerate() {
            let ok = res?;
            if idx == 0 {
                r0 = Some(ok);
            }
        }
        r0.expect("rank 0 result present")
    };

    let mut sorted = rank0.step_times_ms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n_bench_f = bench_steps as f64;
    let mean_step_ms = (rank0.bench_elapsed_s * 1e3) / n_bench_f;
    let p50_step_ms = percentile_sorted(&sorted, 0.50);
    let p95_step_ms = percentile_sorted(&sorted, 0.95);

    let fwd_bwd_ms = rank0.timings.iter().map(|t| t.fwd_bwd_ms).sum::<f64>() / n_bench_f;
    let pack_ms = rank0.timings.iter().map(|t| t.pack_ms).sum::<f64>() / n_bench_f;
    let comm_ms = rank0.timings.iter().map(|t| t.comm_ms).sum::<f64>() / n_bench_f;
    let unpack_ms = rank0.timings.iter().map(|t| t.unpack_ms).sum::<f64>() / n_bench_f;
    let opt_ms = rank0.timings.iter().map(|t| t.opt_ms).sum::<f64>() / n_bench_f;
    let comm_overhead_pct = if mean_step_ms > 0.0 {
        ((pack_ms + comm_ms + unpack_ms) / mean_step_ms) * 100.0
    } else {
        0.0
    };

    let global_tokens =
        (bench_steps * world_size * grad_accum * bench_cfg.batch_size * cfg.seq_len) as f64;
    let global_tokens_per_sec = global_tokens / rank0.bench_elapsed_s.max(1e-9);
    let per_gpu_tokens_per_sec = global_tokens_per_sec / world_size as f64;

    let (algbw_gbps, busbw_gbps) = if world_size > 1 && comm_ms > 0.0 && rank0.grad_bytes > 0 {
        let algbw = (rank0.grad_bytes as f64) / (comm_ms * 1e-3) / 1e9;
        let busbw = algbw * (2.0 * (world_size - 1) as f64) / (world_size as f64);
        (algbw, busbw)
    } else {
        (0.0, 0.0)
    };

    let first_loss = rank0.losses.first().copied().unwrap_or(0.0);
    let last_loss = rank0.losses.last().copied().unwrap_or(0.0);

    // Optional 1-rank reference parity verification (grad_accum_ref = grad_accum * world_size).
    let (parity_max_loss_diff, parity_passed) = if bench_cfg.verify_parity && world_size > 1 {
        let dev0 = make_device(0);
        let mut ref_model = ActiveModel::<B>::init(cfg, bench_cfg.seed, &dev0);
        let mut ref_optim = build_fp32_master_adamw(0.01, 0.999).init();
        let mut ref_muon = if ref_model.is_hybrid() {
            Some(MuonGroup::<B::InnerBackend>::new(MuonConfig::default()))
        } else {
            None
        };
        let mut ref_balancers: Option<Vec<MoEBalancer>> =
            if ref_model.is_hybrid() && cfg.n_experts > 1 {
                Some(
                    (0..cfg.n_layers)
                        .map(|_| MoEBalancer::new(cfg.n_experts, 1e-3, 0.1, BalanceMode::Id))
                        .collect(),
                )
            } else {
                None
            };
        let mut ref_loader =
            PackedLoader::open(shard, cfg.vocab_size, cfg.seq_len, bench_cfg.batch_size)?;
        let sched = CosineSchedule::new(3e-4, (total_steps / 6).max(1), total_steps);
        let ref_accum = grad_accum * world_size;
        let mut max_diff = 0.0f32;
        for (s, &ddp_loss) in rank0.losses.iter().enumerate() {
            let mut batches = Vec::with_capacity(ref_accum);
            for _ in 0..ref_accum {
                batches.push(ref_loader.next_batch()?);
            }
            let progress = s as f32 / total_steps.max(1) as f32;
            let (m_next, ref_loss, _) = train_step_active_unified(
                ref_model,
                &mut ref_optim,
                ref_muon.as_mut(),
                ref_balancers.as_deref_mut(),
                progress,
                &batches,
                sched.lr_at(s),
                1.0,
                chunk_ce,
                MtpStepOptions::default(),
                None,
                None,
                false,
                &dev0,
            )?;
            ref_model = m_next;
            if !ref_loss.is_finite() {
                return Err(TrainError::Invalid(format!(
                    "non-finite parity reference loss at step {s}: {ref_loss}"
                )));
            }
            let diff = (ddp_loss - ref_loss).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
        let tol = if bench_cfg.precision.eq_ignore_ascii_case("bf16") {
            5e-2
        } else {
            1e-3
        };
        (
            Some(max_diff),
            Some(max_diff.is_finite() && max_diff <= tol),
        )
    } else {
        (None, None)
    };

    Ok(DdpBenchReport {
        backend: bench_cfg.backend.clone(),
        comm_backend: bench_cfg.comm_backend.clone(),
        precision: bench_cfg.precision.clone(),
        world_size,
        grad_accum,
        batch_size: bench_cfg.batch_size,
        seq_len: cfg.seq_len,
        bucket_mb: bench_cfg.bucket_mb,
        warmup_steps,
        bench_steps,
        first_step_ms: rank0.first_step_ms,
        mean_step_ms,
        p50_step_ms,
        p95_step_ms,
        fwd_bwd_ms,
        pack_ms,
        comm_ms,
        unpack_ms,
        opt_ms,
        comm_overhead_pct,
        global_tokens_per_sec,
        per_gpu_tokens_per_sec,
        grad_bytes: rank0.grad_bytes,
        algbw_gbps,
        busbw_gbps,
        first_loss,
        last_loss,
        parity_max_loss_diff,
        parity_passed,
    })
}

#[cfg(all(test, feature = "cpu"))]
mod ddp_bench_tests {
    use burn::backend::{Autodiff, NdArray};
    use tempfile::tempdir;

    use super::*;
    use crate::conformance::toy_test_config;
    use crate::data::write_synthetic_u16_shard;
    use crate::dist::LocalHostBackend;

    type CpuAd = Autodiff<NdArray<f32>>;

    #[test]
    fn ddp_bench_2rank_cpu_parity_and_json_report() {
        let mut cfg = toy_test_config();
        cfg.d_model = 32;
        cfg.n_layers = 2;
        cfg.head_dim = 16;
        cfg.d_state = 8;
        cfg.vocab_size = 64;
        cfg.seq_len = 16;
        cfg.chunk_size = Some(8);
        cfg.validate().unwrap();

        let dir = tempdir().unwrap();
        let shard = dir.path().join("bench.bin");
        write_synthetic_u16_shard(&shard, 4096, cfg.vocab_size, 23).unwrap();

        let bcfg = DdpBenchConfig {
            backend: "rust-burn-cpu".into(),
            precision: "fp32".into(),
            comm_backend: "host".into(),
            world_size: 2,
            grad_accum: 1,
            bucket_mb: 1,
            warmup_steps: 1,
            bench_steps: 3,
            batch_size: 2,
            seed: 42,
            verify_parity: true,
        };
        let report = run_ddp_benchmark::<CpuAd, _, _>(
            &cfg,
            &shard,
            &bcfg,
            |_rank| Default::default(),
            |handle| Arc::new(LocalHostBackend::new(handle)),
        )
        .expect("run_ddp_benchmark 2-rank");

        assert_eq!(report.world_size, 2);
        assert!(report.mean_step_ms > 0.0);
        assert!(report.p50_step_ms > 0.0);
        assert!(report.p95_step_ms >= report.p50_step_ms);
        assert!(report.global_tokens_per_sec > 0.0);
        assert!(report.grad_bytes > 0);
        assert_eq!(
            report.parity_passed,
            Some(true),
            "parity failed: max_diff={:?}",
            report.parity_max_loss_diff
        );

        let json = serde_json::to_string_pretty(&report).expect("serialize DdpBenchReport");
        let parsed: DdpBenchReport = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed.world_size, 2);
        assert_eq!(parsed.grad_bytes, report.grad_bytes);
        assert_eq!(parsed.parity_passed, Some(true));
    }

    #[test]
    fn ddp_bench_rejects_zero_args_and_aborts_on_rank_error() {
        let mut cfg = toy_test_config();
        cfg.d_model = 16;
        cfg.n_layers = 1;
        cfg.head_dim = 8;
        cfg.d_state = 4;
        cfg.vocab_size = 32;
        cfg.seq_len = 8;
        cfg.chunk_size = Some(4);
        cfg.validate().unwrap();

        let dir = tempdir().unwrap();
        let shard = dir.path().join("tiny.bin");
        write_synthetic_u16_shard(&shard, 1024, cfg.vocab_size, 3).unwrap();

        let base = DdpBenchConfig {
            backend: "rust-burn-cpu".into(),
            precision: "fp32".into(),
            comm_backend: "host".into(),
            world_size: 2,
            grad_accum: 1,
            bucket_mb: 1,
            warmup_steps: 0,
            bench_steps: 1,
            batch_size: 2,
            seed: 0,
            verify_parity: false,
        };
        for (mut bad, label) in [
            (
                DdpBenchConfig {
                    world_size: 0,
                    ..base.clone()
                },
                "world_size=0",
            ),
            (
                DdpBenchConfig {
                    grad_accum: 0,
                    ..base.clone()
                },
                "grad_accum=0",
            ),
            (
                DdpBenchConfig {
                    batch_size: 0,
                    ..base.clone()
                },
                "batch_size=0",
            ),
        ] {
            let err = run_ddp_benchmark::<CpuAd, _, _>(
                &cfg,
                &shard,
                &bad,
                |_r| Default::default(),
                |h| Arc::new(LocalHostBackend::new(h)),
            );
            assert!(err.is_err(), "expected Err for {label}");
            bad.world_size = 2;
        }

        // Non-existent shard on 2 ranks must fail cleanly and abort peer ranks without hanging.
        let missing = dir.path().join("does_not_exist.bin");
        let res = run_ddp_benchmark::<CpuAd, _, _>(
            &cfg,
            &missing,
            &base,
            |_r| Default::default(),
            |h| Arc::new(LocalHostBackend::new(h)),
        );
        assert!(res.is_err(), "expected Err for missing shard");
    }
}

#[cfg(all(test, feature = "metal", feature = "cpu"))]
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

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(feature = "cpu")]
use gorgon_train::metrics::{HeartbeatPayload, MetricRecord};
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;
use tempfile::tempdir;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_gorgon-train")
}

fn toy_config_json() -> String {
    serde_json::json!({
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
        "moe_d_ff": 32
    })
    .to_string()
}

#[cfg(feature = "cpu")]
fn write_packed_u16_shard(path: &Path, n_tokens: usize, vocab_size: u16, seed: u64) {
    let mut bytes = Vec::with_capacity(n_tokens * 2);
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for _ in 0..n_tokens {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let tok = ((s >> 33) as u16) % vocab_size;
        bytes.extend_from_slice(&tok.to_le_bytes());
    }
    fs::write(path, bytes).expect("write packed u16 shard");
}

fn read_f32_tensors(path: &Path) -> BTreeMap<String, (Vec<usize>, Vec<f32>)> {
    let bytes = fs::read(path).expect("read safetensors");
    let st = SafeTensors::deserialize(&bytes).expect("parse safetensors");
    let mut out = BTreeMap::new();
    for name in st.names() {
        let view = st.tensor(name).expect("tensor view");
        assert_eq!(view.dtype(), Dtype::F32, "expected F32 tensor for {name}");
        let vals: Vec<f32> = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        out.insert(name.to_string(), (view.shape().to_vec(), vals));
    }
    out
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

fn sidecar_config_path(weights_path: &Path) -> PathBuf {
    let mut name = weights_path.as_os_str().to_os_string();
    name.push(".config.json");
    PathBuf::from(name)
}

#[test]
fn cli_inspect_valid_and_invalid_config() {
    let dir = tempdir().unwrap();
    let cfg_path = dir.path().join("toy.json");
    fs::write(&cfg_path, toy_config_json()).unwrap();

    let ok = Command::new(bin_path())
        .args(["inspect", "--config"])
        .arg(&cfg_path)
        .output()
        .expect("run gorgon-train inspect");
    assert!(
        ok.status.success(),
        "inspect failed: stdout={} stderr={}",
        String::from_utf8_lossy(&ok.stdout),
        String::from_utf8_lossy(&ok.stderr)
    );
    let stdout = String::from_utf8_lossy(&ok.stdout);
    assert!(
        stdout.contains("d_model") && stdout.contains("32") && stdout.contains("64"),
        "expected resolved dimensions in inspect output, got: {stdout}"
    );

    let bad_path = dir.path().join("bad.json");
    fs::write(&bad_path, "{ not valid json").unwrap();
    let bad = Command::new(bin_path())
        .args(["inspect", "--config"])
        .arg(&bad_path)
        .output()
        .expect("run gorgon-train inspect with bad config");
    assert!(
        !bad.status.success(),
        "expected non-zero status on malformed config"
    );
}

#[cfg(feature = "cpu")]
#[test]
fn cli_train_forward_backward_checkpoint_and_resume_exactness() {
    let dir = tempdir().unwrap();
    let cfg_path = dir.path().join("toy.json");
    let shard_path = dir.path().join("train.bin");
    fs::write(&cfg_path, toy_config_json()).unwrap();
    write_packed_u16_shard(&shard_path, 512, 64, 42);

    let cont_dir = dir.path().join("cont");
    let cont_weights = dir.path().join("cont.safetensors");
    let cont = Command::new(bin_path())
        .args([
            "train",
            "--backend",
            "cpu",
            "--lr-schedule",
            "wsd",
            "--decay-frac",
            "0.0",
            "--steps",
            "4",
            "--batch-size",
            "2",
            "--ckpt-every",
            "2",
            "--seed",
            "7",
        ])
        .arg("--config")
        .arg(&cfg_path)
        .arg("--shard")
        .arg(&shard_path)
        .arg("--out-dir")
        .arg(&cont_dir)
        .arg("--out-weights")
        .arg(&cont_weights)
        .output()
        .expect("run continuous 4-step train");
    assert!(
        cont.status.success(),
        "continuous train failed: stderr={}",
        String::from_utf8_lossy(&cont.stderr)
    );

    let res_dir = dir.path().join("resumed");
    let res_weights_2 = dir.path().join("res_step2.safetensors");
    let res_weights_4 = dir.path().join("res_step4.safetensors");

    let part1 = Command::new(bin_path())
        .args([
            "train",
            "--backend",
            "cpu",
            "--lr-schedule",
            "wsd",
            "--decay-frac",
            "0.0",
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--ckpt-every",
            "2",
            "--seed",
            "7",
        ])
        .arg("--config")
        .arg(&cfg_path)
        .arg("--shard")
        .arg(&shard_path)
        .arg("--out-dir")
        .arg(&res_dir)
        .arg("--out-weights")
        .arg(&res_weights_2)
        .output()
        .expect("run first 2 steps");
    assert!(
        part1.status.success(),
        "part1 train failed: stderr={}",
        String::from_utf8_lossy(&part1.stderr)
    );

    let part2 = Command::new(bin_path())
        .args([
            "train",
            "--backend",
            "cpu",
            "--lr-schedule",
            "wsd",
            "--decay-frac",
            "0.0",
            "--steps",
            "4",
            "--batch-size",
            "2",
            "--ckpt-every",
            "2",
            "--seed",
            "7",
        ])
        .arg("--config")
        .arg(&cfg_path)
        .arg("--shard")
        .arg(&shard_path)
        .arg("--out-dir")
        .arg(&res_dir)
        .arg("--out-weights")
        .arg(&res_weights_4)
        .output()
        .expect("run resumed steps 2..4");
    assert!(
        part2.status.success(),
        "part2 resumed train failed: stderr={}",
        String::from_utf8_lossy(&part2.stderr)
    );
    let part2_stdout = String::from_utf8_lossy(&part2.stdout);
    assert!(
        part2_stdout.contains("resumed from slot=") && part2_stdout.contains("step=2"),
        "expected part2 to resume from step=2, got stdout: {part2_stdout}"
    );

    // Check metrics.jsonl and heartbeat.json for both runs
    for run_dir in [&cont_dir, &res_dir] {
        let metrics_raw = fs::read_to_string(run_dir.join("metrics.jsonl")).unwrap();
        let records: Vec<MetricRecord> = metrics_raw
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(records.len(), 4, "expected 4 metric lines in {:?}", run_dir);
        assert!(
            records.iter().all(|r| r.loss.is_finite() && r.loss > 0.0),
            "expected finite positive losses"
        );

        let hb: HeartbeatPayload =
            serde_json::from_str(&fs::read_to_string(run_dir.join("heartbeat.json")).unwrap())
                .unwrap();
        assert_eq!(hb.status, "completed");
        assert_eq!(hb.step, 4);

        let latest = fs::read_to_string(run_dir.join("LATEST")).unwrap();
        let slot_dir = run_dir.join(latest.trim());
        assert!(slot_dir.join("weights.safetensors").exists());
        assert!(slot_dir.join("weights.safetensors.config.json").exists());
    }

    // Compare step-by-step losses within <= 1e-4 rel
    let cont_records: Vec<MetricRecord> = fs::read_to_string(cont_dir.join("metrics.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let res_records: Vec<MetricRecord> = fs::read_to_string(res_dir.join("metrics.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    for (c, r) in cont_records.iter().zip(res_records.iter()) {
        assert_eq!(c.step, r.step);
        let rel = (c.loss - r.loss).abs() / c.loss.abs().max(1e-6);
        assert!(
            rel <= 1e-4,
            "step {} loss drift between continuous ({}) and resumed ({}): rel={rel:.3e}",
            c.step,
            c.loss,
            r.loss
        );
    }

    // Compare exported safetensors weights within <= 1e-4 rel fp32
    let cont_st = read_f32_tensors(&cont_weights);
    let res_st = read_f32_tensors(&res_weights_4);
    assert_eq!(
        cont_st.keys().collect::<Vec<_>>(),
        res_st.keys().collect::<Vec<_>>()
    );
    for (name, (c_shape, c_vals)) in &cont_st {
        let (r_shape, r_vals) = &res_st[name];
        assert_eq!(c_shape, r_shape, "shape mismatch for {name}");
        let rel = max_rel_err(c_vals, r_vals);
        assert!(
            rel <= 1e-4,
            "resumed weight drift for {name}: rel={rel:.3e}"
        );
    }
}

#[cfg(feature = "cpu")]
#[test]
fn cli_train_rejects_bf16_on_cpu() {
    let dir = tempdir().unwrap();
    let cfg_path = dir.path().join("toy.json");
    let shard_path = dir.path().join("train.bin");
    let out_dir = dir.path().join("bf16_out");
    fs::write(&cfg_path, toy_config_json()).unwrap();
    write_packed_u16_shard(&shard_path, 256, 64, 99);

    let out = Command::new(bin_path())
        .args([
            "train",
            "--backend",
            "cpu",
            "--precision",
            "bf16",
            "--steps",
            "2",
            "--batch-size",
            "2",
        ])
        .arg("--config")
        .arg(&cfg_path)
        .arg("--shard")
        .arg(&shard_path)
        .arg("--out-dir")
        .arg(&out_dir)
        .output()
        .expect("run gorgon-train with cpu + bf16");

    assert!(
        !out.status.success(),
        "expected failure for --backend cpu --precision bf16"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("bf16") && stderr.contains("cuda"),
        "expected actionable bf16/cuda diagnostic in stderr, got: {stderr}"
    );
    assert!(
        !out_dir.join("LATEST").exists(),
        "no partial checkpoint should be written on rejected precision"
    );
}

#[cfg(feature = "cpu")]
#[test]
fn cli_smoke_subcommand_passes_m4_gate() {
    let dir = tempdir().unwrap();
    let cfg_path = dir.path().join("toy.json");
    let train_shard = dir.path().join("train.bin");
    let val_shard = dir.path().join("val.bin");
    fs::write(&cfg_path, toy_config_json()).unwrap();
    write_packed_u16_shard(&train_shard, 512, 64, 101);
    write_packed_u16_shard(&val_shard, 512, 64, 202);

    let out = Command::new(bin_path())
        .args([
            "smoke",
            "--backend",
            "cpu",
            "--steps",
            "4",
            "--batch-size",
            "2",
            "--seed",
            "11",
        ])
        .arg("--config")
        .arg(&cfg_path)
        .arg("--train-shard")
        .arg(&train_shard)
        .arg("--val-shard")
        .arg(&val_shard)
        .output()
        .expect("run gorgon-train smoke");

    assert!(
        out.status.success(),
        "smoke subcommand failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("smoke PASSED"),
        "expected 'smoke PASSED' in stdout, got: {stdout}"
    );
}

fn write_f32_safetensors(path: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
    let owned: Vec<(&str, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(name, shape, vals)| {
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            (*name, shape.clone(), bytes)
        })
        .collect();
    let views: BTreeMap<String, TensorView<'_>> = owned
        .iter()
        .map(|(name, shape, bytes)| {
            (
                (*name).to_string(),
                TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap(),
            )
        })
        .collect();
    let data = safetensors::serialize(&views, &None).unwrap();
    fs::write(path, data).unwrap();
}

#[test]
fn cli_soup_weighted_average_sidecar_and_validation() {
    let dir = tempdir().unwrap();
    let a_path = dir.path().join("a.safetensors");
    let b_path = dir.path().join("b.safetensors");
    let bad_shape_path = dir.path().join("bad_shape.safetensors");
    let out_path = dir.path().join("souped.safetensors");

    let a_w = vec![1.0_f32, 2.0, 3.0, 4.0];
    let b_w = vec![5.0_f32, 6.0, 7.0, 8.0];
    write_f32_safetensors(&a_path, &[("w", vec![2, 2], a_w.clone())]);
    write_f32_safetensors(&b_path, &[("w", vec![2, 2], b_w.clone())]);
    write_f32_safetensors(&bad_shape_path, &[("w", vec![4], b_w.clone())]);

    let sidecar_src = sidecar_config_path(&a_path);
    let sidecar_content = toy_config_json();
    fs::write(&sidecar_src, &sidecar_content).unwrap();

    let ok = Command::new(bin_path())
        .arg("soup")
        .arg("--inputs")
        .arg(&a_path)
        .arg(&b_path)
        .args(["--weights", "0.25", "0.75"])
        .arg("--output")
        .arg(&out_path)
        .output()
        .expect("run gorgon-train soup");
    assert!(
        ok.status.success(),
        "soup failed: stderr={}",
        String::from_utf8_lossy(&ok.stderr)
    );

    let souped = read_f32_tensors(&out_path);
    let (shape, vals) = &souped["w"];
    assert_eq!(shape, &vec![2, 2]);
    let expected: Vec<f32> = a_w
        .iter()
        .zip(b_w.iter())
        .map(|(&a, &b)| 0.25 * a + 0.75 * b)
        .collect();
    assert!(
        max_rel_err(vals, &expected) <= 1e-6,
        "souped tensor mismatch: got={vals:?} exp={expected:?}"
    );

    let sidecar_dst = sidecar_config_path(&out_path);
    assert!(
        sidecar_dst.exists(),
        "expected soup to copy .config.json sidecar"
    );
    assert_eq!(fs::read_to_string(&sidecar_dst).unwrap(), sidecar_content);

    // Negative weights rejected
    let neg = Command::new(bin_path())
        .arg("soup")
        .arg("--inputs")
        .arg(&a_path)
        .arg(&b_path)
        .args(["--weights", "-0.25", "1.25"])
        .arg("--output")
        .arg(dir.path().join("neg.safetensors"))
        .output()
        .expect("run soup with negative weight");
    assert!(
        !neg.status.success(),
        "expected soup to reject negative weights"
    );

    // Mismatched shapes rejected
    let mismatch = Command::new(bin_path())
        .arg("soup")
        .arg("--inputs")
        .arg(&a_path)
        .arg(&bad_shape_path)
        .arg("--output")
        .arg(dir.path().join("mismatch.safetensors"))
        .output()
        .expect("run soup with mismatched shapes");
    assert!(
        !mismatch.status.success(),
        "expected soup to reject mismatched tensor shapes"
    );
}

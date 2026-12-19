//! Pre-retirement Swift golden parity and 3-OS bit-identity tests for `gorgon-tokenize`.

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use tempfile::TempDir;

#[derive(Debug, Deserialize)]
struct GoldenChecksums {
    corpus: String,
    vocab_size: usize,
    seq_len: usize,
    shard_size_mb: usize,
    fim_rate: String,
    fim_seed: u64,
    tokenizer_json_sha256: String,
    tokenizer_config_json_sha256: String,
    packs: BTreeMap<String, BTreeMap<String, String>>,
}

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_gorgon-tokenize")
}

fn sha256_file(path: &Path) -> String {
    let bytes = std::fs::read(path).expect("read artifact for sha256");
    let digest = Sha256::digest(&bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

#[test]
fn train_and_pack_match_golden_checksums_bit_for_bit() {
    let fixtures = fixtures_dir();
    let golden_raw =
        std::fs::read_to_string(fixtures.join("golden-checksums.json")).expect("read golden");
    let golden: GoldenChecksums =
        serde_json::from_str(&golden_raw).expect("parse golden-checksums.json");

    let corpus = fixtures.join(&golden.corpus);
    let tmp = TempDir::new().unwrap();
    let tok_path = tmp.path().join("tokenizer.json");

    let train_out = Command::new(bin_path())
        .args([
            "train",
            "--in",
            corpus.to_str().unwrap(),
            "--out",
            tok_path.to_str().unwrap(),
            "--vocab-size",
            &golden.vocab_size.to_string(),
        ])
        .output()
        .expect("run gorgon-tokenize train");
    assert!(
        train_out.status.success(),
        "train failed: {}",
        String::from_utf8_lossy(&train_out.stderr)
    );
    assert_eq!(
        sha256_file(&tok_path),
        golden.tokenizer_json_sha256,
        "tokenizer.json SHA-256 diverged from golden reference"
    );
    let cfg_path = tmp.path().join("tokenizer_config.json");
    assert!(
        cfg_path.exists(),
        "train must emit companion tokenizer_config.json"
    );
    assert_eq!(
        sha256_file(&cfg_path),
        golden.tokenizer_config_json_sha256,
        "tokenizer_config.json SHA-256 diverged from golden reference"
    );
    assert!(
        !std::fs::read(&cfg_path).unwrap().contains(&b'\r'),
        "tokenizer_config.json must use LF line endings"
    );

    let modes: [(&str, Vec<String>); 4] = [
        ("off", vec![]),
        (
            "psm",
            vec![
                "--fim-rate".into(),
                golden.fim_rate.clone(),
                "--fim-seed".into(),
                golden.fim_seed.to_string(),
                "--fim-mode".into(),
                "psm".into(),
            ],
        ),
        (
            "spm",
            vec![
                "--fim-rate".into(),
                golden.fim_rate.clone(),
                "--fim-seed".into(),
                golden.fim_seed.to_string(),
                "--fim-mode".into(),
                "spm".into(),
            ],
        ),
        (
            "joint",
            vec![
                "--fim-rate".into(),
                golden.fim_rate.clone(),
                "--fim-seed".into(),
                golden.fim_seed.to_string(),
                "--fim-mode".into(),
                "joint".into(),
            ],
        ),
    ];

    for (name, extra_args) in &modes {
        let out_dir = tmp.path().join(format!("pack-{name}"));
        let mut cmd = Command::new(bin_path());
        cmd.args([
            "pack",
            "--tokenizer",
            tok_path.to_str().unwrap(),
            "--in",
            corpus.to_str().unwrap(),
            "--out",
            out_dir.to_str().unwrap(),
            "--seq-len",
            &golden.seq_len.to_string(),
            "--shard-size-mb",
            &golden.shard_size_mb.to_string(),
        ]);
        cmd.args(extra_args);
        let pack_out = cmd.output().expect("run gorgon-tokenize pack");
        assert!(
            pack_out.status.success(),
            "pack ({name}) failed: {}",
            String::from_utf8_lossy(&pack_out.stderr)
        );

        let expected = golden
            .packs
            .get(*name)
            .unwrap_or_else(|| panic!("missing golden pack entry for {name}"));
        let mut actual_files: Vec<String> = std::fs::read_dir(&out_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        actual_files.sort();
        let expected_files: Vec<String> = expected.keys().cloned().collect();
        assert_eq!(
            actual_files, expected_files,
            "file list mismatch for {name}"
        );

        for (file_name, expected_sha) in expected {
            let actual_sha = sha256_file(&out_dir.join(file_name));
            assert_eq!(
                &actual_sha, expected_sha,
                "SHA-256 mismatch for pack-{name}/{file_name}"
            );
        }
    }

    // Verify `--fim-mode off` produces bit-identical output to default (no FIM flags).
    let off_explicit_dir = tmp.path().join("pack-off-explicit");
    let off_out = Command::new(bin_path())
        .args([
            "pack",
            "--tokenizer",
            tok_path.to_str().unwrap(),
            "--in",
            corpus.to_str().unwrap(),
            "--out",
            off_explicit_dir.to_str().unwrap(),
            "--seq-len",
            &golden.seq_len.to_string(),
            "--shard-size-mb",
            &golden.shard_size_mb.to_string(),
            "--fim-rate",
            "0.5",
            "--fim-mode",
            "off",
        ])
        .output()
        .expect("run gorgon-tokenize pack --fim-mode off");
    assert!(off_out.status.success());
    for (file_name, expected_sha) in golden.packs.get("off").unwrap() {
        assert_eq!(
            &sha256_file(&off_explicit_dir.join(file_name)),
            expected_sha,
            "--fim-mode off must match FIM-disabled golden output"
        );
    }
}

#[test]
fn cli_encode_decode_stats_and_invalid_fim_mode() {
    let fixtures = fixtures_dir();
    let corpus = fixtures.join("parity-corpus.jsonl");
    let tmp = TempDir::new().unwrap();
    let tok_path = tmp.path().join("tokenizer.json");

    assert!(Command::new(bin_path())
        .args([
            "train",
            "--in",
            corpus.to_str().unwrap(),
            "--out",
            tok_path.to_str().unwrap(),
            "--vocab-size",
            "2000",
        ])
        .status()
        .unwrap()
        .success());

    // Encode via stdin (--json) -> decode via stdin
    let sample = "function add(a: number): number { return a + 1; } // π 🚀";
    let mut enc = Command::new(bin_path())
        .args([
            "encode",
            "--tokenizer",
            tok_path.to_str().unwrap(),
            "--json",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    enc.stdin
        .as_mut()
        .unwrap()
        .write_all(sample.as_bytes())
        .unwrap();
    let enc_out = enc.wait_with_output().unwrap();
    assert!(enc_out.status.success());
    let ids: Vec<usize> = serde_json::from_slice(&enc_out.stdout).unwrap();
    assert!(!ids.is_empty());

    let ids_str = ids
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(" ");
    let mut dec = Command::new(bin_path())
        .args(["decode", "--tokenizer", tok_path.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    dec.stdin
        .as_mut()
        .unwrap()
        .write_all(ids_str.as_bytes())
        .unwrap();
    let dec_out = dec.wait_with_output().unwrap();
    assert!(dec_out.status.success());
    assert_eq!(String::from_utf8(dec_out.stdout).unwrap(), sample);

    // Stats --json
    let stats_out = Command::new(bin_path())
        .args([
            "stats",
            "--tokenizer",
            tok_path.to_str().unwrap(),
            "--in",
            corpus.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(stats_out.status.success());
    let stats_json: serde_json::Value = serde_json::from_slice(&stats_out.stdout).unwrap();
    assert!(stats_json["overall"]["docs"].as_u64().unwrap() > 0);

    // Invalid --fim-mode rejected with message naming fim-mode
    let bad_mode = Command::new(bin_path())
        .args([
            "pack",
            "--tokenizer",
            tok_path.to_str().unwrap(),
            "--in",
            corpus.to_str().unwrap(),
            "--out",
            tmp.path().join("bad").to_str().unwrap(),
            "--fim-mode",
            "prefix",
        ])
        .output()
        .unwrap();
    assert!(!bad_mode.status.success());
    let stderr = String::from_utf8_lossy(&bad_mode.stderr);
    assert!(stderr.contains("fim-mode"), "stderr={stderr}");

    // Deterministic LF line endings in generated tokenizer.json (no CRLF).
    assert!(
        !std::fs::read(&tok_path).unwrap().contains(&b'\r'),
        "tokenizer.json must use LF line endings"
    );

    // Invalid --fim-rate values (< 0, > 1, NaN, inf) must fail with non-zero exit code.
    for bad_rate in ["-0.1", "1.5", "NaN", "inf"] {
        let res = Command::new(bin_path())
            .args([
                "pack",
                "--tokenizer",
                tok_path.to_str().unwrap(),
                "--in",
                corpus.to_str().unwrap(),
                "--out",
                tmp.path().join("bad-rate").to_str().unwrap(),
                "--fim-rate",
                bad_rate,
            ])
            .output()
            .unwrap();
        assert!(
            !res.status.success(),
            "--fim-rate {bad_rate} should have failed"
        );
    }

    // Invalid --vocab-size (> 65536 and < 264) must fail.
    for bad_vocab in ["10", "65537"] {
        let res = Command::new(bin_path())
            .args([
                "train",
                "--in",
                corpus.to_str().unwrap(),
                "--out",
                tmp.path().join("bad-tok.json").to_str().unwrap(),
                "--vocab-size",
                bad_vocab,
            ])
            .output()
            .unwrap();
        assert!(
            !res.status.success(),
            "--vocab-size {bad_vocab} should have failed"
        );
    }

    // Invalid --repo-manifest and invalid --chunk-align must fail.
    let bad_manifest_path = tmp.path().join("not-a-manifest.json");
    std::fs::write(&bad_manifest_path, b"{\"not_a_repo\": 1}").unwrap();
    let bad_manifest = Command::new(bin_path())
        .args([
            "pack",
            "--tokenizer",
            tok_path.to_str().unwrap(),
            "--repo-manifest",
            bad_manifest_path.to_str().unwrap(),
            "--out",
            tmp.path().join("bad-repo-out").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad_manifest.status.success());

    let bad_align = Command::new(bin_path())
        .args([
            "pack",
            "--tokenizer",
            tok_path.to_str().unwrap(),
            "--in",
            corpus.to_str().unwrap(),
            "--out",
            tmp.path().join("bad-align-out").to_str().unwrap(),
            "--chunk-align",
            "notanint",
        ])
        .output()
        .unwrap();
    assert!(!bad_align.status.success());

    // Missing input file and unknown subcommand must exit non-zero.
    let missing = Command::new(bin_path())
        .args([
            "encode",
            "--tokenizer",
            tok_path.to_str().unwrap(),
            "--in",
            tmp.path().join("does-not-exist.txt").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!missing.status.success());

    let unknown = Command::new(bin_path())
        .args(["bogus-subcmd"])
        .output()
        .unwrap();
    assert!(!unknown.status.success());

    // All 16 reserved special tokens encode to fixed single IDs 0..16 via CLI.
    for (expected_id, &sp) in gorgon_tok::DEFAULT_SPECIAL_TOKENS.iter().enumerate() {
        let mut sp_enc = Command::new(bin_path())
            .args([
                "encode",
                "--tokenizer",
                tok_path.to_str().unwrap(),
                "--json",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        sp_enc
            .stdin
            .as_mut()
            .unwrap()
            .write_all(sp.as_bytes())
            .unwrap();
        let sp_out = sp_enc.wait_with_output().unwrap();
        assert!(sp_out.status.success());
        let sp_ids: Vec<usize> = serde_json::from_slice(&sp_out.stdout).unwrap();
        assert_eq!(
            sp_ids,
            vec![expected_id],
            "CLI encode mismatch for special token {sp}"
        );
    }

    // --picky-ios valid threshold produces deterministic HF tokenizer.json + tokenizer_config.json
    let picky1 = tmp.path().join("picky1").join("tokenizer.json");
    let picky2 = tmp.path().join("picky2").join("tokenizer.json");
    std::fs::create_dir_all(picky1.parent().unwrap()).unwrap();
    std::fs::create_dir_all(picky2.parent().unwrap()).unwrap();
    for out_p in [&picky1, &picky2] {
        let out = Command::new(bin_path())
            .args([
                "train",
                "--in",
                corpus.to_str().unwrap(),
                "--out",
                out_p.to_str().unwrap(),
                "--vocab-size",
                "600",
                "--picky-ios",
                "0.9",
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "picky-ios 0.9 failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    assert_eq!(
        sha256_file(&picky1),
        sha256_file(&picky2),
        "--picky-ios 0.9 must be deterministic"
    );
    assert!(picky1
        .parent()
        .unwrap()
        .join("tokenizer_config.json")
        .exists());

    // Invalid --picky-ios values must fail.
    for bad_ios in ["0", "0.0", "-0.1", "1.5", "NaN", "inf"] {
        let res = Command::new(bin_path())
            .args([
                "train",
                "--in",
                corpus.to_str().unwrap(),
                "--out",
                tmp.path().join("bad-picky.json").to_str().unwrap(),
                "--vocab-size",
                "600",
                "--picky-ios",
                bad_ios,
            ])
            .output()
            .unwrap();
        assert!(
            !res.status.success(),
            "--picky-ios {bad_ios} should have failed"
        );
    }
}

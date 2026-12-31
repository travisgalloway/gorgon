//! Structured JSONL telemetry (`metrics.jsonl`) and atomic SkyPilot liveness
//! heartbeats (`heartbeat.json`) matching `scripts/train.py`.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::muon::MoEBalancer;
use crate::Result;

/// One structured record in `<out_dir>/metrics.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricRecord {
    pub step: usize,
    pub lr: f64,
    pub loss: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_loss: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_ppl: Option<f64>,
    pub tokens_seen: u64,
    pub tok_per_sec: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moe_load_cv: Option<f64>,
    pub seq_len: usize,
    pub batch_size: usize,
    pub event: String,
}

/// Mean MoE expert load coefficient of variation across all balanced layers.
pub fn mean_moe_load_cv(balancers: Option<&[MoEBalancer]>) -> Option<f64> {
    let bals = balancers?;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for b in bals {
        if let Some(cv) = b.last_load_cv() {
            sum += cv;
            count += 1;
        }
    }
    (count > 0).then_some(sum / count as f64)
}

/// Append-only JSONL telemetry writer for `<out_dir>/metrics.jsonl`.
pub struct MetricsWriter {
    path: PathBuf,
}

impl MetricsWriter {
    pub fn open(out_dir: &Path) -> Result<Self> {
        fs::create_dir_all(out_dir)?;
        Ok(Self {
            path: out_dir.join("metrics.jsonl"),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn append(&self, rec: &MetricRecord) -> Result<()> {
        let mut line = serde_json::to_string(rec)
            .map_err(|e| crate::TrainError::Invalid(format!("serialize metric: {e}")))?;
        line.push('\n');
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        file.write_all(line.as_bytes())?;
        file.flush()?;
        Ok(())
    }
}

/// Liveness heartbeat payload written atomically to `<out_dir>/heartbeat.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeartbeatPayload {
    pub step: usize,
    pub tokens_seen: u64,
    pub status: String,
    pub timestamp_unix_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loss: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tok_per_sec: Option<f64>,
}

/// Atomic writer for `<out_dir>/heartbeat.json` (SkyPilot / `cloud_pod.py` liveness probe).
pub struct HeartbeatWriter {
    path: PathBuf,
}

impl HeartbeatWriter {
    pub fn open(out_dir: &Path) -> Result<Self> {
        fs::create_dir_all(out_dir)?;
        Ok(Self {
            path: out_dir.join("heartbeat.json"),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn write(
        &self,
        step: usize,
        tokens_seen: u64,
        status: &str,
        loss: Option<f64>,
        tok_per_sec: Option<f64>,
    ) -> Result<()> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        let payload = HeartbeatPayload {
            step,
            tokens_seen,
            status: status.to_string(),
            timestamp_unix_s: now,
            loss,
            tok_per_sec,
        };
        let bytes = serde_json::to_vec_pretty(&payload)
            .map_err(|e| crate::TrainError::Invalid(format!("serialize heartbeat: {e}")))?;
        let parent = self.path.parent().unwrap_or_else(|| Path::new("."));
        let tmp = parent.join(format!(".tmp-heartbeat-{}.json", Uuid::new_v4().simple()));
        fs::write(&tmp, bytes)?;
        fs::rename(&tmp, &self.path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn metrics_jsonl_and_heartbeat_schema_roundtrip() {
        let dir = tempdir().unwrap();
        let mw = MetricsWriter::open(dir.path()).unwrap();
        let hb = HeartbeatWriter::open(dir.path()).unwrap();

        mw.append(&MetricRecord {
            step: 0,
            lr: 3e-4,
            loss: 5.21,
            val_loss: None,
            val_ppl: None,
            tokens_seen: 1024,
            tok_per_sec: 8192.5,
            moe_load_cv: Some(0.12),
            seq_len: 128,
            batch_size: 8,
            event: "train".to_string(),
        })
        .unwrap();
        mw.append(&MetricRecord {
            step: 10,
            lr: 2.5e-4,
            loss: 3.15,
            val_loss: Some(3.25),
            val_ppl: Some(25.79),
            tokens_seen: 11264,
            tok_per_sec: 9001.0,
            moe_load_cv: Some(0.08),
            seq_len: 256,
            batch_size: 4,
            event: "eval".to_string(),
        })
        .unwrap();

        hb.write(10, 11264, "running", Some(3.15), Some(9001.0))
            .unwrap();
        hb.write(20, 21504, "completed", Some(2.01), Some(9200.0))
            .unwrap();

        let lines: Vec<String> = fs::read_to_string(mw.path())
            .unwrap()
            .lines()
            .map(String::from)
            .collect();
        assert_eq!(lines.len(), 2);
        let r0: MetricRecord = serde_json::from_str(&lines[0]).unwrap();
        let r1: MetricRecord = serde_json::from_str(&lines[1]).unwrap();
        assert_eq!(r0.event, "train");
        assert!(r0.val_loss.is_none());
        assert_eq!(r1.event, "eval");
        assert!((r1.val_ppl.unwrap() - 25.79).abs() < 1e-6);
        assert!((r1.moe_load_cv.unwrap() - 0.08).abs() < 1e-6);

        let hb_parsed: HeartbeatPayload =
            serde_json::from_str(&fs::read_to_string(hb.path()).unwrap()).unwrap();
        assert_eq!(hb_parsed.step, 20);
        assert_eq!(hb_parsed.tokens_seen, 21504);
        assert_eq!(hb_parsed.status, "completed");
        assert!(hb_parsed.timestamp_unix_s > 0.0);
    }
}

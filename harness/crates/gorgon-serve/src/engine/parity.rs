//! Cross-language Python -> Rust fp32 numerical parity checker.
//!
//! Reads a fixture directory exported by `tests/test_gorgon_serve_parity.py`:
//! - `model.safetensors` + `model.safetensors.config.json`
//! - `fixture.json`: `{ "tokens": [...], "split_at": N, "draft_tokens": [...], "accept_count": M, "tol": 1e-4 }`
//! - `ref_logits.safetensors`: `"prefill"`, `"step"`, `"suffix_prefill"`, `"rollback_next"`

use std::path::Path;

use candle_core::Device;
use serde::Deserialize;

use crate::engine::quant::{view_to_f32_vec, WeightStore};
use crate::engine::{CandleGorgonEngine, Engine};
use crate::error::{Result, ServeError};

#[derive(Debug, Deserialize)]
pub struct ParityFixtureSpec {
    pub tokens: Vec<u32>,
    pub split_at: usize,
    pub draft_tokens: Vec<u32>,
    pub accept_count: usize,
    #[serde(default = "default_tol")]
    pub tol: f32,
}

fn default_tol() -> f32 {
    1e-4
}

#[derive(Debug, Clone)]
pub struct ParityReport {
    pub prefill_rel_err: f32,
    pub step_rel_err: f32,
    pub suffix_prefill_rel_err: f32,
    pub rollback_rel_err: f32,
}

fn max_rel_err(got: &[f32], expected: &[f32]) -> Result<f32> {
    if got.len() != expected.len() {
        return Err(ServeError::State(format!(
            "parity length mismatch: got {} vs expected {}",
            got.len(),
            expected.len()
        )));
    }
    let mut max_diff = 0.0f32;
    let mut max_ref = 1e-6f32;
    for (&a, &b) in got.iter().zip(expected.iter()) {
        if !a.is_finite() || !b.is_finite() {
            return Err(ServeError::State(format!(
                "non-finite value in parity comparison: got={a}, expected={b}"
            )));
        }
        max_diff = max_diff.max((a - b).abs());
        max_ref = max_ref.max(a.abs()).max(b.abs());
    }
    Ok(max_diff / max_ref)
}

/// Run the full fp32 Python-vs-Rust parity suite against an exported fixture directory.
pub fn run_parity_fixture(dir: &Path) -> Result<ParityReport> {
    let weights_path = dir.join("model.safetensors");
    let spec_path = dir.join("fixture.json");
    let ref_path = dir.join("ref_logits.safetensors");

    let spec: ParityFixtureSpec = serde_json::from_str(&std::fs::read_to_string(&spec_path)?)?;
    let mut engine = CandleGorgonEngine::load_from_files(&weights_path, None, Device::Cpu)?;

    let ref_bytes = std::fs::read(&ref_path)?;
    let ref_st = safetensors::SafeTensors::deserialize(&ref_bytes)?;
    let (ref_prefill, _) = view_to_f32_vec("prefill", &ref_st.tensor("prefill")?)?;
    let (ref_step, _) = view_to_f32_vec("step", &ref_st.tensor("step")?)?;
    let (ref_suffix, _) = view_to_f32_vec("suffix_prefill", &ref_st.tensor("suffix_prefill")?)?;
    let (ref_rollback, _) = view_to_f32_vec("rollback_next", &ref_st.tensor("rollback_next")?)?;

    // 1. Full prefill
    let (prefill_logits, _) = engine.prefill(&spec.tokens)?;
    let prefill_vec = prefill_logits.flatten_all()?.to_vec1::<f32>()?;
    let prefill_rel_err = max_rel_err(&prefill_vec, &ref_prefill)?;

    // 2. Step-by-step decode
    let mut step_state = engine.init_state()?;
    let mut step_vec = Vec::with_capacity(ref_step.len());
    for &tok in &spec.tokens {
        let l = engine.step(tok, &mut step_state)?;
        step_vec.extend_from_slice(&l.flatten_all()?.to_vec1::<f32>()?);
    }
    let step_rel_err = max_rel_err(&step_vec, &ref_step)?;

    // 3. Prefix snapshot + stateful suffix prefill
    let prefix = &spec.tokens[..spec.split_at];
    let suffix = &spec.tokens[spec.split_at..];
    let (_, pre_st) = engine.prefill(prefix)?;
    let snap = engine.snapshot(&pre_st);
    let mut restored = engine.restore(&snap);
    let suffix_logits = engine.prefill_with_state(suffix, &mut restored)?;
    let suffix_vec = suffix_logits.flatten_all()?.to_vec1::<f32>()?;
    let suffix_prefill_rel_err = max_rel_err(&suffix_vec, &ref_suffix)?;

    // 4. ReplaySSM verify_block + partial rollback + next step
    let (_, mut rb_state) = engine.prefill(&spec.tokens)?;
    let vout = engine.verify_block(&spec.draft_tokens, &mut rb_state, None)?;
    engine.commit_verify_block(&mut rb_state, &vout.replay, spec.accept_count)?;
    let probe_tok = spec.tokens[0];
    let next_logits = engine.step(probe_tok, &mut rb_state)?;
    let next_vec = next_logits.flatten_all()?.to_vec1::<f32>()?;
    let rollback_rel_err = max_rel_err(&next_vec, &ref_rollback)?;

    let report = ParityReport {
        prefill_rel_err,
        step_rel_err,
        suffix_prefill_rel_err,
        rollback_rel_err,
    };

    if prefill_rel_err > spec.tol
        || step_rel_err > spec.tol
        || suffix_prefill_rel_err > spec.tol
        || rollback_rel_err > spec.tol
    {
        return Err(ServeError::State(format!(
            "parity tolerance {} exceeded: {report:?}",
            spec.tol
        )));
    }
    let _ = WeightStore::from_bytes; // keep import clean
    Ok(report)
}

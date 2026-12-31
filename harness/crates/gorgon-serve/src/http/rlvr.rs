//! RLVR grouped rollout and policy weight lifecycle HTTP/UDS endpoints (#608).
//!
//! Routes:
//! - `POST /v1/rlvr/rollout_group` — single-prefill (`B = 1`) -> batched `B = G` decode
//!   with `fp32`/`fp64` log-probabilities and optional `u16` R3 MoE routing capture.
//! - `POST /v1/admin/reload_weights` — atomic `safetensors` weight swap + mandatory
//!   `PrefixStateCache` eviction + `policy_version` bump.
//! - `POST /v1/admin/sleep` — drop active `Arc<CandleGorgonEngine>` and `PrefixStateCache`
//!   to release device VRAM on colocated `1x-2x` GPU spot pods; subsequent rollouts return
//!   HTTP `503 Service Unavailable` until `/v1/admin/wake`.
//! - `POST /v1/admin/wake` — reload weights from disk/tmpfs and resume serving.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use candle_core::Device;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::engine::{
    BurnDevice, BurnGorgonEngine, CandleGorgonEngine, RolloutGroupOutput, RolloutGroupRequest,
    RolloutLaneOutput, RolloutRoutingCapture, WeightPrecision,
};
use crate::prefix_cache::PrefixStateCache;

/// Backend engine held by `RlvrState` (`Candle` or `Burn`).
#[derive(Clone)]
pub enum RlvrEngine {
    Candle(Arc<CandleGorgonEngine>),
    Burn(Arc<BurnGorgonEngine>),
}

impl RlvrEngine {
    pub fn rollout_group(
        &self,
        req: &RolloutGroupRequest,
        cache: Option<&mut PrefixStateCache>,
    ) -> crate::error::Result<RolloutGroupOutput> {
        match self {
            Self::Candle(e) => e.rollout_group(req, cache),
            Self::Burn(e) => e.rollout_group(req, cache),
        }
    }
}

/// Active rollout policy state guarded by a single `RwLock` so `(engine, policy_version, epoch)`
/// transitions are observed atomically by concurrent rollouts and admin lifecycle calls.
pub struct ActivePolicy {
    pub engine: Option<RlvrEngine>,
    pub policy_version: u64,
    pub epoch: u64,
}

/// Shared RLVR rollout state with a single fixed lock order: ALWAYS acquire `policy` before `cache`,
/// and NEVER acquire `policy` while holding `cache`.
pub struct RlvrState {
    pub policy: RwLock<ActivePolicy>,
    /// Paired `(epoch, PrefixStateCache)`; only used by a rollout when `cache.epoch == rollout_epoch`.
    pub cache: Mutex<(u64, PrefixStateCache)>,
    pub device: Device,
    pub burn_device: Option<BurnDevice>,
    pub precision: WeightPrecision,
    pub materialize_quant: bool,
    pub last_weights_path: Mutex<Option<PathBuf>>,
    pub last_config_path: Mutex<Option<PathBuf>>,
    /// When `false` (dual-mode alongside `SchedulerHandle`), `/v1/admin/{sleep,wake,reload_weights}`
    /// return HTTP `409 Conflict` so `SchedulerHandle` never leaks VRAM or serves stale weights.
    pub admin_lifecycle_enabled: bool,
}

impl RlvrState {
    pub fn new(
        engine: Option<Arc<CandleGorgonEngine>>,
        cache_entries: usize,
        device: Device,
        weights_path: Option<PathBuf>,
        config_path: Option<PathBuf>,
    ) -> Self {
        Self {
            policy: RwLock::new(ActivePolicy {
                engine: engine.map(RlvrEngine::Candle),
                policy_version: 0,
                epoch: 0,
            }),
            cache: Mutex::new((0, PrefixStateCache::new(cache_entries))),
            device,
            burn_device: None,
            precision: WeightPrecision::F32,
            materialize_quant: false,
            last_weights_path: Mutex::new(weights_path),
            last_config_path: Mutex::new(config_path),
            admin_lifecycle_enabled: true,
        }
    }

    pub fn new_burn(
        engine: Option<Arc<BurnGorgonEngine>>,
        cache_entries: usize,
        burn_device: BurnDevice,
        weights_path: Option<PathBuf>,
        config_path: Option<PathBuf>,
    ) -> Self {
        Self {
            policy: RwLock::new(ActivePolicy {
                engine: engine.map(RlvrEngine::Burn),
                policy_version: 0,
                epoch: 0,
            }),
            cache: Mutex::new((0, PrefixStateCache::new(cache_entries))),
            device: Device::Cpu,
            burn_device: Some(burn_device),
            precision: WeightPrecision::F32,
            materialize_quant: false,
            last_weights_path: Mutex::new(weights_path),
            last_config_path: Mutex::new(config_path),
            admin_lifecycle_enabled: true,
        }
    }

    /// Enable or disable `/v1/admin/{sleep,wake,reload_weights}` lifecycle mutations.
    pub fn with_admin_lifecycle(mut self, enabled: bool) -> Self {
        self.admin_lifecycle_enabled = enabled;
        self
    }

    /// Configure weight precision and quantized materialization used by `/v1/admin/{reload_weights,wake}`.
    pub fn with_load_options(
        mut self,
        precision: WeightPrecision,
        materialize_quant: bool,
    ) -> Self {
        self.precision = precision;
        self.materialize_quant = materialize_quant;
        self
    }

    pub fn policy_version(&self) -> u64 {
        self.policy.read().map(|p| p.policy_version).unwrap_or(0)
    }

    pub fn epoch(&self) -> u64 {
        self.policy.read().map(|p| p.epoch).unwrap_or(0)
    }

    pub fn is_sleeping(&self) -> bool {
        self.policy
            .read()
            .map(|guard| guard.engine.is_none())
            .unwrap_or(true)
    }

    pub fn cache_len(&self) -> usize {
        self.cache.lock().map(|c| c.1.len()).unwrap_or(0)
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct RolloutGroupHttpResponse {
    pub policy_version: u64,
    pub prompt_prefill_count: usize,
    pub lanes: Vec<RolloutLaneOutput>,
    pub routing: Option<RolloutRoutingCapture>,
}

#[derive(Debug, Deserialize)]
pub struct ReloadWeightsRequest {
    pub weights_path: String,
    #[serde(default)]
    pub config_path: Option<String>,
    pub policy_version: u64,
}

#[derive(Debug, Deserialize, Default)]
pub struct WakeRequest {
    #[serde(default)]
    pub weights_path: Option<String>,
    #[serde(default)]
    pub config_path: Option<String>,
    #[serde(default)]
    pub policy_version: Option<u64>,
}

fn json_error(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": msg.into() }))).into_response()
}

fn admin_lifecycle_disabled_response() -> Response {
    json_error(
        StatusCode::CONFLICT,
        "admin lifecycle routes (/v1/admin/sleep, /v1/admin/wake, /v1/admin/reload_weights) \
         are disabled in dual-mode because SchedulerHandle retains its own engine instance; \
         launch `gorgon-serve --rlvr-only` for colocated sleep/wake and hot weight reload",
    )
}

/// Build a standalone RLVR + admin `axum` router (also mounted onto the main server router).
pub fn build_rlvr_router(state: Arc<RlvrState>) -> Router {
    Router::new()
        .route("/healthz", get(rlvr_healthz))
        .route("/v1/rlvr/rollout_group", post(rollout_group))
        .route("/v1/admin/reload_weights", post(reload_weights))
        .route("/v1/admin/sleep", post(sleep_engine))
        .route("/v1/admin/wake", post(wake_engine))
        .with_state(state)
}

async fn rlvr_healthz(State(state): State<Arc<RlvrState>>) -> Json<Value> {
    let (sleeping, policy_version) = state
        .policy
        .read()
        .map(|p| (p.engine.is_none(), p.policy_version))
        .unwrap_or((true, 0));
    Json(json!({
        "status": if sleeping { "sleeping" } else { "ok" },
        "policy_version": policy_version,
        "sleeping": sleeping,
        "cache_entries": state.cache_len(),
    }))
}

/// `POST /v1/rlvr/rollout_group`
pub async fn rollout_group(
    State(state): State<Arc<RlvrState>>,
    Json(req): Json<RolloutGroupRequest>,
) -> Response {
    let (engine, version, epoch) = {
        let guard = match state.policy.read() {
            Ok(g) => g,
            Err(_) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "rlvr policy lock poisoned",
                );
            }
        };
        let Some(ref eng) = guard.engine else {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "error": "rollout engine is sleeping; call /v1/admin/wake first",
                    "sleeping": true,
                    "policy_version": guard.policy_version,
                })),
            )
                .into_response();
        };
        (eng.clone(), guard.policy_version, guard.epoch)
    };

    let state_bg = Arc::clone(&state);
    let join_res = tokio::task::spawn_blocking(move || {
        // Lock order invariant: never acquire `policy` while holding `cache`.
        let mut cache_guard = state_bg
            .cache
            .lock()
            .map_err(|_| crate::error::ServeError::State("prefix cache lock poisoned".into()))?;
        let cache_opt = if cache_guard.0 == epoch {
            Some(&mut cache_guard.1)
        } else {
            None
        };
        engine.rollout_group(&req, cache_opt)
    })
    .await;

    match join_res {
        Ok(Ok(out)) => (
            StatusCode::OK,
            Json(RolloutGroupHttpResponse {
                policy_version: version,
                prompt_prefill_count: out.prompt_prefill_count,
                lanes: out.lanes,
                routing: out.routing,
            }),
        )
            .into_response(),
        Ok(Err(crate::error::ServeError::BadRequest(msg))) => {
            json_error(StatusCode::BAD_REQUEST, msg)
        }
        Ok(Err(err)) => json_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
        Err(join_err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("rollout worker panicked: {join_err}"),
        ),
    }
}

/// `POST /v1/admin/reload_weights`
pub async fn reload_weights(
    State(state): State<Arc<RlvrState>>,
    Json(req): Json<ReloadWeightsRequest>,
) -> Response {
    if !state.admin_lifecycle_enabled {
        return admin_lifecycle_disabled_response();
    }
    let weights_path = PathBuf::from(&req.weights_path);
    if !weights_path.exists() {
        return json_error(
            StatusCode::BAD_REQUEST,
            format!("weights_path does not exist: {}", req.weights_path),
        );
    }
    let config_path = req.config_path.as_ref().map(PathBuf::from);
    let device = state.device.clone();
    let burn_device = state.burn_device;
    let precision = state.precision;
    let materialize_quant = state.materialize_quant;
    let wp_load = weights_path.clone();
    let cp_load = config_path.clone();

    let loaded = tokio::task::spawn_blocking(move || match burn_device {
        Some(bdev) => BurnGorgonEngine::load_from_files_with_precision(
            &wp_load,
            cp_load.as_deref(),
            bdev,
            precision,
        )
        .map(|e| RlvrEngine::Burn(Arc::new(e))),
        None => CandleGorgonEngine::load_from_files_with_options(
            &wp_load,
            cp_load.as_deref(),
            device,
            precision,
            materialize_quant,
        )
        .map(|e| RlvrEngine::Candle(Arc::new(e))),
    })
    .await;

    let new_engine = match loaded {
        Ok(Ok(eng)) => eng,
        Ok(Err(err)) => return json_error(StatusCode::BAD_REQUEST, err.to_string()),
        Err(join_err) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("reload worker panicked: {join_err}"),
            )
        }
    };

    // Fixed lock order: policy.write() -> cache.lock().
    let evicted = {
        let mut policy_guard = match state.policy.write() {
            Ok(g) => g,
            Err(_) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "rlvr policy lock poisoned",
                )
            }
        };
        let mut cache_guard = match state.cache.lock() {
            Ok(g) => g,
            Err(_) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "prefix cache lock poisoned",
                )
            }
        };
        let new_epoch = policy_guard.epoch.wrapping_add(1);
        policy_guard.engine = Some(new_engine);
        policy_guard.policy_version = req.policy_version;
        policy_guard.epoch = new_epoch;
        let prev = cache_guard.1.len();
        cache_guard.1.clear();
        cache_guard.0 = new_epoch;
        prev
    };
    if let Ok(mut lp) = state.last_weights_path.lock() {
        *lp = Some(weights_path);
    }
    if let Ok(mut lc) = state.last_config_path.lock() {
        *lc = config_path;
    }

    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "policy_version": req.policy_version,
            "cache_evicted": true,
            "evicted_entries": evicted,
        })),
    )
        .into_response()
}

/// `POST /v1/admin/sleep`
pub async fn sleep_engine(State(state): State<Arc<RlvrState>>) -> Response {
    if !state.admin_lifecycle_enabled {
        return admin_lifecycle_disabled_response();
    }
    // Fixed lock order: policy.write() -> cache.lock().
    let (policy_version, evicted) = {
        let mut policy_guard = match state.policy.write() {
            Ok(g) => g,
            Err(_) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "rlvr policy lock poisoned",
                )
            }
        };
        let mut cache_guard = match state.cache.lock() {
            Ok(g) => g,
            Err(_) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "prefix cache lock poisoned",
                )
            }
        };
        let new_epoch = policy_guard.epoch.wrapping_add(1);
        policy_guard.engine = None;
        policy_guard.epoch = new_epoch;
        let prev = cache_guard.1.len();
        cache_guard.1.clear();
        cache_guard.0 = new_epoch;
        (policy_guard.policy_version, prev)
    };

    (
        StatusCode::OK,
        Json(json!({
            "status": "sleeping",
            "sleeping": true,
            "policy_version": policy_version,
            "evicted_entries": evicted,
        })),
    )
        .into_response()
}

/// `POST /v1/admin/wake`
pub async fn wake_engine(
    State(state): State<Arc<RlvrState>>,
    req: Option<Json<WakeRequest>>,
) -> Response {
    if !state.admin_lifecycle_enabled {
        return admin_lifecycle_disabled_response();
    }
    let wake_req = req.map(|Json(r)| r).unwrap_or_default();
    let weights_path = match wake_req.weights_path {
        Some(p) => PathBuf::from(p),
        None => match state.last_weights_path.lock().ok().and_then(|g| g.clone()) {
            Some(p) => p,
            None => {
                return json_error(
                    StatusCode::BAD_REQUEST,
                    "wake requires weights_path when no previous weights_path is known",
                );
            }
        },
    };
    if !weights_path.exists() {
        return json_error(
            StatusCode::BAD_REQUEST,
            format!("weights_path does not exist: {}", weights_path.display()),
        );
    }
    let config_path = wake_req
        .config_path
        .map(PathBuf::from)
        .or_else(|| state.last_config_path.lock().ok().and_then(|g| g.clone()));
    let device = state.device.clone();
    let burn_device = state.burn_device;
    let precision = state.precision;
    let materialize_quant = state.materialize_quant;
    let wp_load = weights_path.clone();
    let cp_load = config_path.clone();

    let loaded = tokio::task::spawn_blocking(move || match burn_device {
        Some(bdev) => BurnGorgonEngine::load_from_files_with_precision(
            &wp_load,
            cp_load.as_deref(),
            bdev,
            precision,
        )
        .map(|e| RlvrEngine::Burn(Arc::new(e))),
        None => CandleGorgonEngine::load_from_files_with_options(
            &wp_load,
            cp_load.as_deref(),
            device,
            precision,
            materialize_quant,
        )
        .map(|e| RlvrEngine::Candle(Arc::new(e))),
    })
    .await;

    let new_engine = match loaded {
        Ok(Ok(eng)) => eng,
        Ok(Err(err)) => return json_error(StatusCode::BAD_REQUEST, err.to_string()),
        Err(join_err) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("wake worker panicked: {join_err}"),
            )
        }
    };

    // Fixed lock order: policy.write() -> cache.lock().
    let policy_version = {
        let mut policy_guard = match state.policy.write() {
            Ok(g) => g,
            Err(_) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "rlvr policy lock poisoned",
                )
            }
        };
        let mut cache_guard = match state.cache.lock() {
            Ok(g) => g,
            Err(_) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "prefix cache lock poisoned",
                )
            }
        };
        let new_epoch = policy_guard.epoch.wrapping_add(1);
        policy_guard.engine = Some(new_engine);
        if let Some(ver) = wake_req.policy_version {
            policy_guard.policy_version = ver;
        }
        policy_guard.epoch = new_epoch;
        cache_guard.1.clear();
        cache_guard.0 = new_epoch;
        policy_guard.policy_version
    };
    if let Ok(mut lp) = state.last_weights_path.lock() {
        *lp = Some(weights_path);
    }
    if let Ok(mut lc) = state.last_config_path.lock() {
        *lc = config_path;
    }

    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "sleeping": false,
            "policy_version": policy_version,
        })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use axum::body::Body;
    use axum::http::Request;
    use candle_core::Tensor;
    use http_body_util::BodyExt;
    use safetensors::tensor::{Dtype, TensorView};
    use tower::ServiceExt;

    use crate::engine::config::ModelConfig;

    fn tiny_rlvr_config() -> ModelConfig {
        serde_json::from_str(
            r#"{
                "d_model": 32,
                "n_layers": 2,
                "d_state": 8,
                "expand": 2,
                "d_conv": 4,
                "head_dim": 16,
                "vocab_size": 64,
                "chunk_size": 4,
                "block_mode": "paired",
                "attn_layers": [1],
                "n_attn_heads": 4,
                "n_kv_heads": 2,
                "attn_qk_norm": true,
                "attn_output_gate": true,
                "n_experts": 4,
                "top_k": 2,
                "n_shared_experts": 1
            }"#,
        )
        .unwrap()
    }

    fn export_engine_to_safetensors(
        engine: &CandleGorgonEngine,
        dir: &std::path::Path,
        stem: &str,
    ) -> PathBuf {
        let mut raw_bytes: HashMap<String, (Vec<usize>, Vec<u8>)> = HashMap::new();
        let mut insert_t = |name: String, t: &Tensor| {
            let dims = t.dims().to_vec();
            let vals = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            raw_bytes.insert(name, (dims, bytes));
        };

        insert_t("embedding.weight".to_string(), &engine.embedding);
        insert_t("norm_f.weight".to_string(), &engine.norm_f.weight);

        for (i, layer) in engine.layers.iter().enumerate() {
            let crate::engine::model::LayerBlock::Paired { mixer, moe } = layer else {
                panic!("expected paired layer in test");
            };
            let mp = format!("layers.{i}.mixer");
            match mixer.as_ref() {
                crate::engine::model::MixerLayer::Mamba2(m) => {
                    insert_t(format!("{mp}.norm.weight"), &m.norm.weight);
                    insert_t(
                        format!("{mp}.in_proj.weight"),
                        &m.in_proj.to_dense_weight().unwrap(),
                    );
                    insert_t(format!("{mp}.conv.weight"), &m.conv_w);
                    insert_t(format!("{mp}.conv.bias"), &m.conv_b);
                    insert_t(
                        format!("{mp}.ssm.x_proj.weight"),
                        &m.x_proj.to_dense_weight().unwrap(),
                    );
                    insert_t(
                        format!("{mp}.ssm.dt_proj.weight"),
                        &m.dt_proj.to_dense_weight().unwrap(),
                    );
                    if let crate::engine::quant::LinearLayer::Dense {
                        bias: Some(ref b), ..
                    } = m.dt_proj
                    {
                        insert_t(format!("{mp}.ssm.dt_proj.bias"), b);
                    }
                    insert_t(format!("{mp}.ssm.A_log"), &m.a_log);
                    insert_t(format!("{mp}.ssm.D"), &m.d_skip);
                    insert_t(
                        format!("{mp}.out_proj.weight"),
                        &m.out_proj.to_dense_weight().unwrap(),
                    );
                }
                crate::engine::model::MixerLayer::Attention(a) => {
                    insert_t(format!("{mp}.norm.weight"), &a.norm.weight);
                    insert_t(
                        format!("{mp}.qkv_proj.weight"),
                        &a.qkv_proj.to_dense_weight().unwrap(),
                    );
                    if let Some(ref qn) = a.q_norm {
                        insert_t(format!("{mp}.q_norm.weight"), &qn.weight);
                    }
                    if let Some(ref kn) = a.k_norm {
                        insert_t(format!("{mp}.k_norm.weight"), &kn.weight);
                    }
                    if let Some(ref gp) = a.g_proj {
                        insert_t(
                            format!("{mp}.g_proj.weight"),
                            &gp.to_dense_weight().unwrap(),
                        );
                    }
                    insert_t(
                        format!("{mp}.o_proj.weight"),
                        &a.o_proj.to_dense_weight().unwrap(),
                    );
                }
                crate::engine::model::MixerLayer::Gdn2(_) => unreachable!(),
            }
            let ep = format!("layers.{i}.moe");
            insert_t(format!("{ep}.norm.weight"), &moe.norm.weight);
            insert_t(
                format!("{ep}.router.weight"),
                &moe.router.to_dense_weight().unwrap(),
            );
            for (e, exp) in moe.experts.iter().enumerate() {
                insert_t(
                    format!("{ep}.experts.{e}.gate.weight"),
                    &exp.gate.to_dense_weight().unwrap(),
                );
                insert_t(
                    format!("{ep}.experts.{e}.up.weight"),
                    &exp.up.to_dense_weight().unwrap(),
                );
                insert_t(
                    format!("{ep}.experts.{e}.down.weight"),
                    &exp.down.to_dense_weight().unwrap(),
                );
            }
            for (s, se) in moe.shared_experts.iter().enumerate() {
                insert_t(
                    format!("{ep}.shared_experts.{s}.gate.weight"),
                    &se.gate.to_dense_weight().unwrap(),
                );
                insert_t(
                    format!("{ep}.shared_experts.{s}.up.weight"),
                    &se.up.to_dense_weight().unwrap(),
                );
                insert_t(
                    format!("{ep}.shared_experts.{s}.down.weight"),
                    &se.down.to_dense_weight().unwrap(),
                );
            }
        }

        let views: Vec<(String, TensorView<'_>)> = raw_bytes
            .iter()
            .map(|(k, (shape, data))| {
                (
                    k.clone(),
                    TensorView::new(Dtype::F32, shape.clone(), data.as_slice()).unwrap(),
                )
            })
            .collect();
        let weights_path = dir.join(format!("{stem}.safetensors"));
        safetensors::serialize_to_file(views, &None, &weights_path).unwrap();
        let cfg_path = ModelConfig::sidecar_path_for(&weights_path);
        std::fs::write(&cfg_path, serde_json::to_string(&engine.config).unwrap()).unwrap();
        weights_path
    }

    async fn post_json(app: &Router, uri: &str, body: Value) -> (StatusCode, Value) {
        let req = Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let json_val: Value = serde_json::from_slice(&bytes).unwrap();
        (status, json_val)
    }

    #[tokio::test]
    async fn rlvr_rollout_reload_sleep_wake_lifecycle() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tiny_rlvr_config();
        let eng_v0 = CandleGorgonEngine::new_random_for_test(cfg.clone(), 11).unwrap();
        let eng_v1 = CandleGorgonEngine::new_random_for_test(cfg, 22).unwrap();

        let path_v0 = export_engine_to_safetensors(&eng_v0, tmp.path(), "policy_v0");
        let path_v1 = export_engine_to_safetensors(&eng_v1, tmp.path(), "policy_v1");

        let state = Arc::new(RlvrState::new(
            Some(Arc::new(eng_v0)),
            8,
            Device::Cpu,
            Some(path_v0),
            None,
        ));
        let app = build_rlvr_router(Arc::clone(&state));

        // 1. Rollout group at policy_version = 0 populates prefix cache and returns routing + logps.
        let (status, body) = post_json(
            &app,
            "/v1/rlvr/rollout_group",
            json!({
                "prompt_ids": [1, 2, 3, 4],
                "group_size": 3,
                "max_new_tokens": 4,
                "temperature": 0.8,
                "top_k": 10,
                "seeds": [10, 20, 30],
                "return_logprobs": true,
                "return_routing": true
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["policy_version"], 0);
        assert_eq!(body["prompt_prefill_count"], 1);
        assert_eq!(body["lanes"].as_array().unwrap().len(), 3);
        assert!(!body["routing"]["data"].as_array().unwrap().is_empty());
        assert_eq!(state.cache_len(), 1);

        // 2. Reload weights to policy_version = 1 must evict prefix cache and bump policy_version.
        let (status, reload_body) = post_json(
            &app,
            "/v1/admin/reload_weights",
            json!({
                "weights_path": path_v1.to_string_lossy(),
                "policy_version": 1
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(reload_body["policy_version"], 1);
        assert_eq!(reload_body["cache_evicted"], true);
        assert_eq!(reload_body["evicted_entries"], 1);
        assert_eq!(state.cache_len(), 0);

        // 3. Rollout after reload reports policy_version = 1.
        let (status, body_v1) = post_json(
            &app,
            "/v1/rlvr/rollout_group",
            json!({
                "prompt_ids": [1, 2, 3, 4],
                "group_size": 2,
                "max_new_tokens": 3,
                "temperature": 0.0,
                "return_logprobs": true,
                "return_routing": false
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body_v1["policy_version"], 1);
        assert_eq!(state.cache_len(), 1);

        // 4. Sleep drops engine + cache; subsequent rollout returns 503 Service Unavailable.
        let (status, sleep_body) = post_json(&app, "/v1/admin/sleep", json!({})).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(sleep_body["sleeping"], true);
        assert!(state.is_sleeping());
        assert_eq!(state.cache_len(), 0);

        let (status, err_body) = post_json(
            &app,
            "/v1/rlvr/rollout_group",
            json!({
                "prompt_ids": [1, 2],
                "group_size": 1,
                "max_new_tokens": 2
            }),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(err_body["sleeping"], true);

        // 5. Wake restores weights and resumes rollouts with updated policy_version.
        let (status, wake_body) = post_json(
            &app,
            "/v1/admin/wake",
            json!({
                "weights_path": path_v1.to_string_lossy(),
                "policy_version": 2
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(wake_body["sleeping"], false);
        assert_eq!(wake_body["policy_version"], 2);
        assert!(!state.is_sleeping());

        let (status, body_v2) = post_json(
            &app,
            "/v1/rlvr/rollout_group",
            json!({
                "prompt_ids": [1, 2, 3],
                "group_size": 2,
                "max_new_tokens": 3,
                "temperature": 0.0
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body_v2["policy_version"], 2);
    }

    #[tokio::test]
    async fn rlvr_adversarial_edge_cases_and_reload_failure_rollback() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tiny_rlvr_config(); // vocab_size = 64
        let eng = CandleGorgonEngine::new_random_for_test(cfg, 33).unwrap();
        let valid_path = export_engine_to_safetensors(&eng, tmp.path(), "valid");

        let state = Arc::new(RlvrState::new(
            Some(Arc::new(eng)),
            8,
            Device::Cpu,
            Some(valid_path),
            None,
        ));
        let app = build_rlvr_router(Arc::clone(&state));

        // 1. Empty prompt_ids -> 400
        let (status, _) = post_json(
            &app,
            "/v1/rlvr/rollout_group",
            json!({ "prompt_ids": [], "group_size": 2, "max_new_tokens": 2 }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        // 2. Out-of-range prompt token id (>= vocab_size=64) -> 400 (not 500)
        let (status, err) = post_json(
            &app,
            "/v1/rlvr/rollout_group",
            json!({ "prompt_ids": [1, 64, 3], "group_size": 2, "max_new_tokens": 2 }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(err["error"].as_str().unwrap().contains("out of range"));

        // 3. group_size == 0 -> 400
        let (status, _) = post_json(
            &app,
            "/v1/rlvr/rollout_group",
            json!({ "prompt_ids": [1, 2], "group_size": 0, "max_new_tokens": 2 }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        // 4. max_new_tokens == 0 -> 200 with empty completions and seq_logp == 0.0
        let (status, zero_body) = post_json(
            &app,
            "/v1/rlvr/rollout_group",
            json!({
                "prompt_ids": [1, 2, 3],
                "group_size": 2,
                "max_new_tokens": 0,
                "return_logprobs": true,
                "return_routing": true
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(zero_body["prompt_prefill_count"], 1);
        for lane in zero_body["lanes"].as_array().unwrap() {
            assert!(lane["token_ids"].as_array().unwrap().is_empty());
            assert!(lane["token_logps"].as_array().unwrap().is_empty());
            assert_eq!(lane["seq_logp"].as_f64().unwrap(), 0.0);
        }
        assert_eq!(zero_body["routing"]["seq_len"], 3);
        assert_eq!(state.cache_len(), 1);

        // 5. Out-of-range eos_ids does not crash step_batch_with_routing
        let (status, eos_body) = post_json(
            &app,
            "/v1/rlvr/rollout_group",
            json!({
                "prompt_ids": [1, 2],
                "group_size": 2,
                "max_new_tokens": 3,
                "eos_ids": [9999],
                "temperature": 0.0
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(eos_body["lanes"].as_array().unwrap().len(), 2);

        // 6. Corrupt / nonexistent reload_weights preserves prior engine, cache, and policy_version
        let corrupt = tmp.path().join("corrupt.safetensors");
        std::fs::write(&corrupt, b"not-valid-safetensors").unwrap();
        let (status, _) = post_json(
            &app,
            "/v1/admin/reload_weights",
            json!({
                "weights_path": corrupt.to_string_lossy(),
                "policy_version": 99
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(state.policy_version(), 0);
        assert!(!state.is_sleeping());
        assert_eq!(state.cache_len(), 2);
    }

    #[tokio::test]
    async fn rlvr_epoch_isolates_cache_across_transitions_and_stale_rollouts() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tiny_rlvr_config();
        let eng = CandleGorgonEngine::new_random_for_test(cfg, 44).unwrap();
        let path_v0 = export_engine_to_safetensors(&eng, tmp.path(), "epoch_v0");

        let state = Arc::new(RlvrState::new(
            Some(Arc::new(eng)),
            8,
            Device::Cpu,
            Some(path_v0.clone()),
            None,
        ));
        let app = build_rlvr_router(Arc::clone(&state));

        assert_eq!(state.epoch(), 0);
        assert_eq!(state.cache.lock().unwrap().0, 0);

        // 1. Rollout at epoch 0 populates cache.
        let (status, _) = post_json(
            &app,
            "/v1/rlvr/rollout_group",
            json!({ "prompt_ids": [1, 2, 3], "group_size": 2, "max_new_tokens": 2, "temperature": 0.0 }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state.cache_len(), 1);

        // 2. Reload with the SAME policy_version=0 still advances monotonic epoch and clears cache.
        let (status, _) = post_json(
            &app,
            "/v1/admin/reload_weights",
            json!({ "weights_path": path_v0.to_string_lossy(), "policy_version": 0 }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state.epoch(), 1);
        assert_eq!(state.cache.lock().unwrap().0, 1);
        assert_eq!(state.cache_len(), 0);

        // 3. Simulate a stale rollout whose captured policy epoch (1) lags behind cache.epoch (2):
        //    the rollout must still succeed without polluting the newer epoch's PrefixStateCache.
        state.cache.lock().unwrap().0 = 2;
        let (status, body) = post_json(
            &app,
            "/v1/rlvr/rollout_group",
            json!({ "prompt_ids": [1, 2, 3], "group_size": 2, "max_new_tokens": 2, "temperature": 0.0 }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["lanes"].as_array().unwrap().len(), 2);
        assert_eq!(
            state.cache_len(),
            0,
            "stale-epoch rollout must not write into newer epoch's prefix cache"
        );

        // 4. Restore matching epoch; next rollout populates cache normally.
        state.cache.lock().unwrap().0 = state.epoch();
        let (status, _) = post_json(
            &app,
            "/v1/rlvr/rollout_group",
            json!({ "prompt_ids": [1, 2, 3], "group_size": 2, "max_new_tokens": 2, "temperature": 0.0 }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state.cache_len(), 1);

        // 5. Sleep & wake each advance epoch monotonically and keep cache.epoch in sync.
        let (status, _) = post_json(&app, "/v1/admin/sleep", json!({})).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state.epoch(), 2);
        assert_eq!(state.cache.lock().unwrap().0, 2);
        assert_eq!(state.cache_len(), 0);

        let (status, _) = post_json(&app, "/v1/admin/wake", json!({})).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state.epoch(), 3);
        assert_eq!(state.cache.lock().unwrap().0, 3);
    }

    #[tokio::test]
    async fn rlvr_dual_mode_disables_admin_lifecycle_routes() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tiny_rlvr_config();
        let eng = CandleGorgonEngine::new_random_for_test(cfg, 55).unwrap();
        let path = export_engine_to_safetensors(&eng, tmp.path(), "dual_mode");

        let state = Arc::new(
            RlvrState::new(
                Some(Arc::new(eng)),
                8,
                Device::Cpu,
                Some(path.clone()),
                None,
            )
            .with_admin_lifecycle(false),
        );
        let app = build_rlvr_router(Arc::clone(&state));

        // Rollout remains available in dual-mode.
        let (status, _) = post_json(
            &app,
            "/v1/rlvr/rollout_group",
            json!({ "prompt_ids": [1, 2], "group_size": 2, "max_new_tokens": 2, "temperature": 0.0 }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state.cache_len(), 1);

        // All three admin lifecycle routes return 409 Conflict instructing callers to use --rlvr-only.
        for (uri, payload) in [
            ("/v1/admin/sleep", json!({})),
            ("/v1/admin/wake", json!({})),
            (
                "/v1/admin/reload_weights",
                json!({ "weights_path": path.to_string_lossy(), "policy_version": 1 }),
            ),
        ] {
            let (status, err) = post_json(&app, uri, payload).await;
            assert_eq!(status, StatusCode::CONFLICT, "expected 409 on {uri}");
            assert!(
                err["error"].as_str().unwrap().contains("--rlvr-only"),
                "expected --rlvr-only guidance in 409 response for {uri}"
            );
        }

        // Engine, policy_version, epoch, and prefix cache remain untouched.
        assert!(!state.is_sleeping());
        assert_eq!(state.policy_version(), 0);
        assert_eq!(state.epoch(), 0);
        assert_eq!(state.cache_len(), 1);
    }
}

use std::sync::atomic::Ordering;

use axum::extract::State;
use axum::Json;
use serde::Serialize;

use crate::state::AppState;

#[derive(Serialize)]
pub struct HealthResponse {
    status: &'static str,
    backend: &'static str,
    replicas: usize,
    active_requests: Vec<usize>,
}

pub async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    let active: Vec<usize> = state
        .workers
        .iter()
        .map(|w| w.active_requests.load(Ordering::Relaxed))
        .collect();

    let backend = if cfg!(feature = "cuda") {
        "CUDA"
    } else if cfg!(feature = "tensorrt") {
        "TensorRT"
    } else if cfg!(feature = "coreml") {
        "CoreML"
    } else if cfg!(feature = "directml") {
        "DirectML"
    } else {
        "CPU"
    };

    Json(HealthResponse {
        status: "ok",
        backend,
        replicas: state.len(),
        active_requests: active,
    })
}

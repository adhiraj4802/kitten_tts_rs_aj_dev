use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use anyhow::Result;
use kitten_tts::model::KittenTTS;

/// A single model replica with an active-request counter for load balancing.
pub struct Worker {
    pub model: Mutex<KittenTTS>,
    pub active_requests: AtomicUsize,
}

/// Pool of model replicas with least-busy worker selection.
pub struct WorkerPool {
    pub workers: Vec<Worker>,
}

impl WorkerPool {
    /// Load `num_replicas` independent model instances from `model_dir`.
    pub fn new(model_dir: &Path, num_replicas: usize) -> Result<Self> {
        let mut workers = Vec::with_capacity(num_replicas);
        for i in 0..num_replicas {
            tracing::info!("Loading replica {}/{} ...", i + 1, num_replicas);
            let model = KittenTTS::from_dir(model_dir)?;
            workers.push(Worker {
                model: Mutex::new(model),
                active_requests: AtomicUsize::new(0),
            });
        }
        Ok(Self { workers })
    }

    /// Select the worker with the fewest in-flight requests.
    pub fn least_busy(&self) -> &Worker {
        self.workers
            .iter()
            .min_by_key(|w| w.active_requests.load(Ordering::Relaxed))
            .expect("WorkerPool must have at least one worker")
    }

    /// Number of replicas in the pool.
    pub fn len(&self) -> usize {
        self.workers.len()
    }
}

/// Guard that decrements the worker's active-request counter on drop.
pub struct WorkerGuard<'a> {
    pub worker: &'a Worker,
}

impl<'a> WorkerGuard<'a> {
    pub fn new(worker: &'a Worker) -> Self {
        worker.active_requests.fetch_add(1, Ordering::Relaxed);
        Self { worker }
    }
}

impl<'a> Drop for WorkerGuard<'a> {
    fn drop(&mut self) {
        self.worker.active_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

pub type AppState = std::sync::Arc<WorkerPool>;

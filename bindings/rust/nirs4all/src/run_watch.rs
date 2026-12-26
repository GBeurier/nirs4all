//! Follow a run: receive each finished task, and stop the run.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use dag_ml_core::{RunListener, TaskEvent};
use serde::Serialize;

use crate::runs::RunError;

/// One finished task of a run.
#[derive(Debug, Serialize)]
pub struct RunEvent<'a> {
    /// The recipe and the dataset, in a call with several: each pair counts its own folds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pair: Option<&'a str>,
    #[serde(flatten)]
    pub task: &'a TaskEvent,
}

/// Both are called on the thread that started the run.
#[derive(Clone)]
pub struct RunWatcher {
    pub on_task: Arc<dyn Fn(&RunEvent<'_>) + Send + Sync>,
    /// True stops the run. It is asked after each task, and while the workers compute.
    pub stop: Arc<dyn Fn() -> bool + Send + Sync>,
}

/// Call `run`, whose trainings `watcher` follows. The error of a run that it stopped has
/// `stopped`.
pub fn watch<T>(
    watcher: RunWatcher,
    run: impl FnOnce() -> Result<T, RunError>,
) -> Result<T, RunError> {
    let stopped = Arc::new(AtomicBool::new(false));
    let asked = Arc::clone(&stopped);
    let RunWatcher { on_task, stop } = watcher;
    let listener = RunListener {
        on_task: Arc::new(move |task| {
            let pair = crate::run_options::pair();
            let pair = pair.as_deref();
            on_task(&RunEvent { pair, task });
        }),
        stop: Arc::new(move || {
            if stop() {
                asked.store(true, Ordering::SeqCst);
            }
            asked.load(Ordering::SeqCst)
        }),
    };
    let done = dag_ml_core::observe_tasks(listener, run);
    done.map_err(|error| RunError {
        stopped: stopped.load(Ordering::SeqCst),
        ..error
    })
}

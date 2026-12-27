//! Follow a run: receive each finished task, and stop the run.
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use dag_ml_core::{HostHpoCheckpoint, RunListener, TaskEvent};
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

/// All are called on the thread that started the run.
#[derive(Clone)]
pub struct RunWatcher {
    pub on_task: Arc<dyn Fn(&RunEvent<'_>) + Send + Sync>,
    /// Receives all the finished trials of the search of `tuning` after each new one.
    pub on_trial: Arc<dyn Fn(&HostHpoCheckpoint) + Send + Sync>,
    /// True stops the run. It is asked after each task and each trial, and while the workers
    /// compute.
    pub stop: Arc<dyn Fn() -> bool + Send + Sync>,
}

thread_local! {
    static ASKED: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
    static WATCHER: RefCell<Option<RunWatcher>> = const { RefCell::new(None) };
}

/// Whether the caller stopped the run of this thread.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn is_stopped() -> bool {
    let asked = ASKED.with_borrow(Clone::clone);
    asked.is_some_and(|asked| asked.load(Ordering::SeqCst))
}

/// Give the finished trials to the caller. False when it stops the run.
pub(crate) fn tell_trials(trials: &HostHpoCheckpoint) -> bool {
    let Some(watcher) = WATCHER.with_borrow(Clone::clone) else {
        return true;
    };
    (watcher.on_trial)(trials);
    !(watcher.stop)()
}

/// Call `run`, whose trainings `watcher` follows. The error of a run that it stopped has
/// `stopped`.
pub fn watch<T>(
    watcher: RunWatcher,
    run: impl FnOnce() -> Result<T, RunError>,
) -> Result<T, RunError> {
    let stopped = Arc::new(AtomicBool::new(false));
    let asked = Arc::clone(&stopped);
    let RunWatcher {
        on_task,
        on_trial,
        stop,
    } = watcher;
    let watcher = RunWatcher {
        on_task,
        on_trial,
        stop: Arc::new(move || {
            if stop() {
                asked.store(true, Ordering::SeqCst);
            }
            asked.load(Ordering::SeqCst)
        }),
    };
    let on_task = Arc::clone(&watcher.on_task);
    let listener = RunListener {
        on_task: Arc::new(move |task| {
            let pair = crate::run_options::pair();
            let pair = pair.as_deref();
            on_task(&RunEvent { pair, task });
        }),
        stop: Arc::clone(&watcher.stop),
    };
    let before = ASKED.replace(Some(Arc::clone(&stopped)));
    let watcher = WATCHER.replace(Some(watcher));
    let done = dag_ml_core::observe_tasks(listener, run);
    ASKED.set(before);
    WATCHER.set(watcher);
    done.map_err(|error| RunError {
        stopped: stopped.load(Ordering::SeqCst),
        ..error
    })
}

//! How a recipe run computes: `n_jobs`, its workers, `checkpoint`, the file of its finished
//! folds, `workspace`, where the run is kept, and `results_path`, the folder that gets one
//! experiment for each run. None changes a score, so they are no part of the recipe, of the
//! signed request or of the results.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use dag_ml_core::{DagMlError, RunCheckpoint, TrainingRequest, TrainingSupport};
use serde_json::Value;

use crate::methods::host::{host_session, Hosts};
use crate::methods::MethodsRuntime;
use crate::pipeline_workflow::dsl_search::KeptStudy;
use crate::runs::RunError;

pub(crate) const RUN_OPTIONS: [&str; 4] = ["n_jobs", "checkpoint", "workspace", "results_path"];

pub(crate) struct RunOptions {
    workers: usize,
    checkpoint: Option<RunCheckpoint>,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))] // A page has no folder.
    workspace: Option<PathBuf>,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    results_path: Option<PathBuf>,
    /// The hosts of the workers that ended, for the next training of the run.
    idle: Mutex<Vec<Hosts>>,
}

#[derive(Clone, Default)]
struct Current {
    options: Option<Arc<RunOptions>>,
    /// The recipe and the dataset, in a call with several.
    pair: String,
    /// Whether the call has several of them.
    several: bool,
    /// Where the searches of `finetune_params` keep their trials.
    study: Option<Arc<KeptStudy>>,
}

thread_local! {
    static CURRENT: RefCell<Current> = RefCell::default();
}

fn during<T>(current: Current, run: impl FnOnce() -> T) -> T {
    struct Restore(Current);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.set(std::mem::take(&mut self.0));
        }
    }
    let _before = Restore(CURRENT.replace(current));
    run()
}

/// Call `run`, one recipe on one dataset, of `several` in the call.
pub(crate) fn at_place<T>(pair: &str, several: bool, run: impl FnOnce() -> T) -> T {
    let mut current = CURRENT.with_borrow(Clone::clone);
    current.pair = pair.into();
    current.several = several;
    during(current, run)
}

/// Call `run`, whose `finetune_params` keep their trials in `study`.
pub(crate) fn with_study<T>(study: Option<KeptStudy>, run: impl FnOnce() -> T) -> T {
    let mut current = CURRENT.with_borrow(Clone::clone);
    current.study = study.map(Arc::new);
    during(current, run)
}

pub(crate) fn study() -> Option<Arc<KeptStudy>> {
    CURRENT.with_borrow(|current| current.study.clone())
}

/// The recipe and the dataset of the run of this thread, in a call with several.
pub(crate) fn pair() -> Option<String> {
    let pair = CURRENT.with_borrow(|current| current.pair.clone());
    (!pair.is_empty()).then_some(pair)
}

/// Whether the call runs several recipes, or several datasets.
pub(crate) fn has_several_pairs() -> bool {
    CURRENT.with_borrow(|current| current.several)
}

/// Call `run` with the options of this record. Without one, those of the caller stay.
pub(crate) fn with_options<T>(
    record: &Value,
    run: impl FnOnce() -> Result<T, RunError>,
) -> Result<T, RunError> {
    let given = |name: &str| record.get(name).filter(|value| !value.is_null());
    if RUN_OPTIONS.iter().all(|name| given(name).is_none()) {
        return run();
    }
    let path = |name: &str| match given(name).map(Value::as_str) {
        None => Ok(None),
        Some(Some(path)) if !path.is_empty() => Ok(Some(path)),
        Some(_) => Err(format!("`{name}` must be a path")),
    };
    let (checkpoint, workspace) = (path("checkpoint")?, path("workspace")?);
    let results_path = path("results_path")?;
    let workers = given("n_jobs").map_or(Ok(1), workers)?;
    let files = [checkpoint, workspace, results_path]
        .iter()
        .any(Option::is_some);
    if cfg!(target_arch = "wasm32") && (workers > 1 || files) {
        return Err(RunError::unsupported(
            "a run in WebAssembly has one worker and no file: leave out `checkpoint`, \
             `workspace` and `results_path`, and set `n_jobs` to 1",
        ));
    }
    let options = RunOptions {
        workers,
        checkpoint: checkpoint.map(RunCheckpoint::open).transpose()?,
        workspace: workspace.map(PathBuf::from),
        results_path: results_path.map(PathBuf::from),
        idle: Mutex::default(),
    };
    let current = Current {
        options: Some(Arc::new(options)),
        ..Current::default()
    };
    during(current, run)
}

fn workers(jobs: &Value) -> Result<usize, String> {
    match jobs.as_i64() {
        Some(-1) => Ok(std::thread::available_parallelism().map_or(1, usize::from)),
        Some(jobs @ 1..) => Ok(jobs as usize),
        _ => Err(format!(
            "`n_jobs` is {jobs}: write a number of workers from 1, or -1 for one per processor"
        )),
    }
}

/// The workspace that keeps the runs of this call.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn workspace() -> Option<PathBuf> {
    CURRENT.with_borrow(|current| current.options.as_ref()?.workspace.clone())
}

/// The folder that gets one experiment for each run of this call.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn results_path() -> Option<PathBuf> {
    CURRENT.with_borrow(|current| current.options.as_ref()?.results_path.clone())
}

/// Whether the run keeps its finished folds.
pub(crate) fn has_checkpoint() -> bool {
    CURRENT
        .with_borrow(|current| current.options.as_ref()?.checkpoint.as_ref().map(|_| ()))
        .is_some()
}

/// What this run took from the checkpoint of an earlier attempt.
pub(crate) fn checkpoint_notice() -> Option<String> {
    CURRENT.with_borrow(|current| {
        let checkpoint = current.options.as_ref()?.checkpoint.as_ref()?;
        checkpoint.notice(&current.pair)
    })
}

/// Give the training of `request` the support that its run asks for.
pub(crate) fn supported<T>(
    request: &TrainingRequest,
    runtime: &MethodsRuntime,
    train: impl FnOnce(TrainingSupport<'_>) -> dag_ml_core::Result<T>,
) -> dag_ml_core::Result<T> {
    let Current { options, pair, .. } = CURRENT.with_borrow(Clone::clone);
    let Some(options) = options else {
        return train(TrainingSupport::default());
    };
    let checkpoint = options.checkpoint.as_ref();
    let versions = checkpoint
        .map(|_| versions(&request.graph, runtime))
        .transpose()?;
    let session = host_session();
    let worker = |work: &mut dyn FnMut()| {
        let Some(session) = &session else {
            work();
            return Ok(());
        };
        let idle = || options.idle.lock().unwrap_or_else(PoisonError::into_inner);
        let ready = idle().pop();
        let hosts = match ready {
            Some(hosts) => hosts,
            None => session.worker_hosts().map_err(|error| {
                let message = format!("a worker of `n_jobs` did not start: {error}");
                DagMlError::RuntimeValidation(message)
            })?,
        };
        session.with(Arc::clone(&hosts), work);
        idle().push(hosts);
        Ok(())
    };
    train(TrainingSupport {
        workers: Some(options.workers),
        checkpoint,
        place: &pair,
        versions: versions.as_ref(),
        worker: Some(&worker),
        projection: None,
    })
}

/// Versions of the libraries that fit the steps of `request`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn versions(
    graph: &dag_ml_core::GraphSpec,
    runtime: &MethodsRuntime,
) -> dag_ml_core::Result<BTreeMap<String, String>> {
    let failed = DagMlError::RuntimeValidation;
    let methods = runtime.identity().map_err(|e| failed(e.to_string()))?;
    let methods = format!("{} ({})", methods.version, &methods.library_sha256[..12]);
    let core = env!("CARGO_PKG_VERSION").to_string();
    let mut versions = BTreeMap::from([("n4m".into(), methods), ("nirs4all".into(), core)]);
    if let Some(session) = host_session() {
        let nodes = graph.nodes.iter();
        for id in nodes.filter_map(|node| node.params.get("method_id")?.as_str()) {
            let method = crate::methods::host::host_method(&session, id).map_err(failed)?;
            let Some(method) = method else { continue };
            let library = method.library.as_deref();
            let library = library.and_then(|library| library.rsplit_once(' '));
            if let Some((name, version)) = library {
                versions.insert(name.into(), version.into());
            }
            if let Some(code) = method.code {
                versions.insert(format!("the code of {id}"), code);
            }
        }
    }
    Ok(versions)
}

/// A run in WebAssembly has no checkpoint.
#[cfg(target_arch = "wasm32")]
pub(crate) fn versions(
    _: &dag_ml_core::GraphSpec,
    _: &MethodsRuntime,
) -> dag_ml_core::Result<BTreeMap<String, String>> {
    Ok(BTreeMap::new())
}

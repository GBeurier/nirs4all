//! Keep a run in the workspace that its option `workspace` names: a finished run with its
//! results and its models, a failed one with its error. `results_path` names a folder that
//! gets the same files, without a catalog.
use std::cell::RefCell;
use std::path::Path;

use dag_ml_core::{HostHpoTerminalTrial, TrialNames};
use dag_ml_results::store::Trial;
use serde_json::{json, Value};

use crate::native_workspace::{self, runs, CATALOG, SCHEMA};
use crate::pipeline_workflow::dsl_pipeline::{DslFit, ScoredRun};
use crate::runs::RunError;

fn call(root: &Path, operation: Value) -> Result<Value, String> {
    let request = json!({"schema": SCHEMA, "operation": operation});
    let answer = native_workspace::execute(root, &request.to_string(), None);
    answer.map_err(|error| format!("the workspace {}: {error}", root.display()))
}

/// Create the workspace when the folder has none.
pub(crate) fn ensure(root: &Path) -> Result<(), String> {
    if root.join(CATALOG).is_file() {
        return Ok(());
    }
    let parent = root.parent().filter(|path| !path.as_os_str().is_empty());
    std::fs::create_dir_all(parent.unwrap_or(Path::new("."))).map_err(|e| e.to_string())?;
    let operation = json!({
        "name": "create", "project_id": "workspace", "allow_existing_directory": true
    });
    let created = call(root, operation).map(drop);
    // Another program can create the same workspace at this moment. Its catalog comes last.
    for _ in 0..20 {
        if created.is_ok() || root.join(CATALOG).is_file() {
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    created
}

thread_local! {
    /// The finished trials of the search of the present run.
    static TRIALS: RefCell<Vec<Trial>> = const { RefCell::new(Vec::new()) };
}

/// Keep the new ones of the finished trials of a search: a run that fails later still has them.
pub(crate) fn keep_trials(finished: &[HostHpoTerminalTrial], names: &TrialNames) {
    use HostHpoTerminalTrial::{Complete, Failed, Pruned};
    if crate::run_options::workspace().is_none() {
        return;
    }
    let shown = |trial: &HostHpoTerminalTrial| {
        let (state, params, score, error) = match trial {
            Complete { evidence } => ("completed", &evidence.params, Some(evidence.score), None),
            Pruned { evidence } => ("pruned", &evidence.params, None, None),
            Failed { params, error, .. } => ("failed", params, None, Some(error.clone())),
        };
        Trial {
            state: state.into(),
            params: names.written(params.clone()),
            score,
            error,
            ..Trial::default()
        }
    };
    TRIALS.with_borrow_mut(|kept| {
        let new = finished.iter().skip(kept.len());
        kept.extend(new.map(shown));
    });
}

/// Write the files of a run once, and keep them at each place that the user named. A place that
/// fails costs neither the result nor the other place.
fn save(run_id: &str, run: &mut ScoredRun) {
    let root = crate::run_options::workspace();
    let folder = crate::run_options::results_path();
    if root.is_none() && folder.is_none() {
        return;
    }
    let (record, store) = run;
    let files = crate::run_folder::files(record, store);
    let (mut kept, mut failed) = (false, Vec::new());
    let mut note = |place: &str, saved: Result<(), String>| match saved {
        Ok(()) => kept = true,
        Err(error) => failed.push(format!("{place}: {error}")),
    };
    if let Some(folder) = folder {
        let folder = folder.join(crate::run_folder::run_name(run_id));
        let files = files.as_ref().map_err(String::clone);
        let saved = files.and_then(|files| crate::run_folder::write(&folder, files));
        note("the results are not written", saved);
    }
    if let Some(root) = root {
        let files = files.as_ref().map_err(String::clone);
        let saved = files.and_then(|files| {
            runs::save(&root, files)
                .map_err(|error| format!("the workspace {}: {error}", root.display()))
        });
        if saved.is_ok() {
            let notice = format!("The workspace {} keeps this run.", root.display());
            store.run.notices.push(notice);
        }
        note("the run is not saved", saved);
    }
    let only = match kept {
        true => ". The other place has this run",
        false => ". This result exists only in the program that made it: export it to keep it",
    };
    let failed = failed.into_iter().map(|error| format!("{error}{only}"));
    store.run.warnings.extend(failed);
}

/// Call `run`, one recipe on the dataset `dataset_name`. A run that the caller stopped, or that this
/// version cannot run, is no failed run.
pub(crate) fn kept(
    run_id: &str,
    name: &Value,
    dataset_name: &Value,
    run: impl FnOnce() -> Result<DslFit, RunError>,
) -> Result<DslFit, RunError> {
    let run = || {
        let mut fit = run()?;
        // Steps without a model have no scores to keep.
        if let DslFit::Scored(record) = &mut fit {
            save(run_id, record);
        }
        Ok(fit)
    };
    let Some(root) = crate::run_options::workspace() else {
        return run();
    };
    ensure(&root)?;
    let started = crate::clock::now();
    TRIALS.take();
    let ran = run();
    let trials = TRIALS.take();
    let mut error = match ran {
        Ok(record) => return Ok(record),
        Err(error) => error,
    };
    if !error.unsupported && !crate::run_watch::is_stopped() {
        let mut failed = json!({
            "name": "record_failed_run", "run_id": run_id, "error": error.message,
            "dataset": dataset_name, "recipe": name,
            "started": started, "completed": crate::clock::now(), "trials": trials,
        });
        let fields = failed.as_object_mut().expect("a mapping");
        fields.retain(|_, value| !value.is_null());
        if let Err(refusal) = call(&root, failed) {
            error.message += &format!(". The failed run is not recorded: {refusal}");
        }
    }
    Err(error)
}

#[cfg(test)]
#[path = "run_workspace_tests.rs"]
mod tests;

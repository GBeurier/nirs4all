//! Keep a run in the workspace that its option `workspace` names: a finished run with its
//! results and its model, a failed one with its error. `results_path` names a folder that
//! gets the same experiment, without a catalog.
use std::cell::RefCell;
use std::path::Path;

use dag_ml_core::{HostHpoTerminalTrial, TrialNames};
use serde_json::{json, Value};

use crate::native_workspace::{self, CATALOG, SCHEMA};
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
    static TRIALS: RefCell<Vec<Value>> = const { RefCell::new(Vec::new()) };
}

/// Keep the new ones of the finished trials of a search: a run that fails later still has them.
pub(crate) fn keep_trials(finished: &[HostHpoTerminalTrial], names: &TrialNames) {
    use HostHpoTerminalTrial::{Complete, Failed, Pruned};
    if crate::run_options::workspace().is_none() {
        return;
    }
    let shown = |trial: &HostHpoTerminalTrial| match trial {
        Complete { evidence } => json!({"status": "scored", "score": evidence.score,
            "params": names.written(evidence.params.clone())}),
        Pruned { evidence } => {
            json!({"status": "pruned", "params": names.written(evidence.params.clone())})
        }
        Failed { params, error, .. } => json!({"status": "failed", "error": error,
            "params": names.written(params.clone())}),
    };
    TRIALS.with_borrow_mut(|kept| {
        let new = finished.iter().skip(kept.len());
        kept.extend(new.map(shown));
    });
}

/// Keep the same files at both destinations before converting the result rows to JSON.
fn save(run_id: &str, run: &mut ScoredRun) {
    let root = crate::run_options::workspace();
    let folder = crate::run_options::results_path().map(|p| p.join(run_id.replace(':', "-")));
    if root.is_none() && folder.is_none() {
        return;
    }
    let (record, native, proofs) = run;
    let files = native.encoded_results().map_err(|e| e.to_string());
    let saved = files.and_then(|files| {
        crate::results::write_run(
            record,
            native,
            files,
            proofs.take(),
            folder.as_deref(),
            root.as_deref(),
        )
    });
    if let Err(error) = saved {
        let reason = if folder.is_some() && !error.starts_with("the workspace ") {
            "the results are not written"
        } else {
            "the run is not saved"
        };
        if let Some(warnings) = native.manifest["run"]["warnings"].as_array_mut() {
            warnings.push(json!(format!("{reason}: {error}. This result exists only in the program that made it: export it to keep it")));
        }
    }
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
            "started_at": started, "completed_at": crate::clock::now(), "trials": trials,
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

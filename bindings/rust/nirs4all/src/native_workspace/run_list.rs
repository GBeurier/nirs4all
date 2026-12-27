//! One row for each run of a workspace, finished or failed.
use super::{is_experiment, query_run, Catalog, Result};
use crate::results_read::read_results;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::Path;

/// The runs by date. `dataset` keeps those of one dataset.
pub(super) fn find(root: &Path, view: &Catalog, dataset: Option<&str>) -> Result<Value> {
    let mut found = Vec::new();
    for run in &view.runs {
        if is_experiment(run).unwrap_or(false) {
            found.extend(measured(&query_run(root, run, false, false)?, dataset)?);
        } else if dataset.is_none_or(|name| run["dataset_id"] == name) {
            // A multimodal run and a training of DAG-ML have no results to read here.
            found.push(json!({
                "run_id": run["run_id"], "name": run["recipe_id"], "status": "finished",
                "datasets": run["dataset_id"].as_str().as_slice(),
            }));
        }
    }
    let failed = view.failed_runs.iter();
    let failed = failed.filter(|run| dataset.is_none_or(|name| run["dataset"] == name));
    found.extend(failed.map(|run| {
        json!({
            "run_id": run["run_id"], "name": run["recipe"], "status": "failed",
            "started_at": run["started_at"], "completed_at": run["completed_at"],
            "datasets": run["dataset"].as_str().as_slice(), "error": run["error"],
            "trials": run["trials"],
        })
    }));
    // The dates are text that sorts by time. A run of an earlier version has none.
    let date = |run: &Value| run["completed_at"].as_str().map(String::from);
    found.sort_by_cached_key(date);
    Ok(found.into())
}

fn measured(results: &Value, dataset: Option<&str>) -> Result<Option<Value>> {
    let request = json!({"name": "query", "filters": {"dataset": dataset}});
    let rows = read_results(results, &request)?;
    if rows.is_empty() {
        return Ok(None);
    }
    let each = |field: &str| -> BTreeSet<&str> {
        rows.iter().filter_map(|row| row[field].as_str()).collect()
    };
    let (manifest, run) = (&results["manifest"], &results["manifest"]["run"]);
    Ok(Some(json!({
        "run_id": manifest["run_id"], "name": run["pipeline"], "status": "finished",
        "started_at": run["started_at"], "completed_at": run["completed_at"],
        "datasets": each("dataset"), "models": each("model_name"),
        "task_types": each("task_type"), "metrics": each("metric"),
        "variants": each("variant_id").len(),
        "selected_variant": manifest["selected_variant_id"],
        "failed_variants": results["score_set"]["failed_variants"].as_array().map_or(0, Vec::len),
        "warnings": run["warnings"],
    })))
}

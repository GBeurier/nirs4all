//! One call that runs several recipes on several datasets, and the error of a run.
//!
//! The record has `datasets`, each one with its `dataset` and its optional `folds` and
//! `operands`, and `pipelines`. The answer holds the complete record of each pair, datasets
//! first. `results-read` ranks the results of all of them together. A pair whose operator fails
//! in cross-validation is in `failed`, and `warnings` says it: the others go on.
use std::collections::BTreeSet;
use std::fmt;
use std::path::Path;

use dag_ml_core::{failure_warning, DagMlError};
use serde_json::{json, Map, Value};

use crate::pipeline_workflow::dsl_pipeline::run_dsl_fields;
use crate::run_options::{at_place, RUN_OPTIONS};
#[cfg(not(target_arch = "wasm32"))]
pub use crate::run_watch::RunEvent;
pub use crate::run_watch::{watch, RunWatcher};
use crate::written_recipe::{self, is_native, RECIPE_OPTIONS};

/// Schema of the records of several runs.
pub const RUNS_SCHEMA: &str = "nirs4all.pipeline-runs.v1";

/// Why a recipe did not run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RunError {
    pub message: String,
    /// The recipe is well formed, and this version does not run it yet. Otherwise the recipe,
    /// the data or an operator is at fault.
    pub unsupported: bool,
    /// The caller stopped the run.
    pub stopped: bool,
    /// The type and the text of the error of an operator that failed in cross-validation, with
    /// the fold. A call with several recipes goes on without this one.
    pub operator: Option<String>,
}

impl RunError {
    pub(crate) fn unsupported(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            unsupported: true,
            stopped: false,
            operator: None,
        }
    }
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RunError {}

impl From<String> for RunError {
    fn from(message: String) -> Self {
        Self {
            message,
            unsupported: false,
            stopped: false,
            operator: None,
        }
    }
}

impl From<&str> for RunError {
    fn from(message: &str) -> Self {
        message.to_owned().into()
    }
}

impl From<DagMlError> for RunError {
    fn from(error: DagMlError) -> Self {
        Self {
            message: error.to_string(),
            unsupported: error.is_unsupported(),
            stopped: false,
            operator: match error {
                DagMlError::OperatorFailure { summary, .. } => Some(summary),
                _ => None,
            },
        }
    }
}

impl From<RunError> for String {
    fn from(error: RunError) -> Self {
        error.message
    }
}

/// Run each recipe of `pipelines` on each dataset of `datasets`. The failure of an operator in
/// cross-validation leaves out its pair, as it does for a variant of one recipe. Every other
/// error stops the call, and so does the first one when no pair worked.
pub(crate) fn run_pairs(
    record: &Value,
    source_id: &str,
    library: &Path,
    run_id: &str,
) -> Result<Value, RunError> {
    let list = |name: &str| match record[name].as_array() {
        Some(items) if !items.is_empty() => Ok(items),
        _ => Err(format!("`{name}` must be a list that is not empty")),
    };
    let (datasets, pipelines) = (list("datasets")?, list("pipelines")?);
    let is_option = |key: &str| RUN_OPTIONS.contains(&key) || RECIPE_OPTIONS.contains(&key);
    let of_call =
        |key: &&str| ["datasets", "pipelines", "prediction_names"].contains(key) || is_option(key);
    if let Some(key) = keys(record).find(|key| !of_call(key)) {
        return Err(format!("`{key}` belongs in an item of `datasets`").into());
    }
    let (mut runs, mut failed, mut texts, mut first) = (Vec::new(), Vec::new(), Vec::new(), None);
    let names = distinct_names(datasets);
    let several = datasets.len() * pipelines.len() > 1;
    for (d, dataset) in datasets.iter().enumerate() {
        if let Some(key) = keys(dataset).find(|key| key.starts_with("pipeline") || *key == "stack")
        {
            return Err(format!("datasets[{d}]: write `{key}` in `pipelines`").into());
        }
        if let Some(key) = keys(dataset).find(|key| is_option(key)) {
            return Err(format!("datasets[{d}]: write `{key}` beside `datasets`").into());
        }
        for (p, pipeline) in pipelines.iter().enumerate() {
            let fields = dataset.as_object().into_iter().flatten();
            let fields = fields.filter(|(name, _)| *name != "dataset");
            let fields = fields.map(|(name, value)| (name.clone(), value.clone()));
            let mut one: Map<_, _> = fields.collect();
            if let Some(names) = record.get("prediction_names") {
                if one
                    .insert("prediction_names".into(), names.clone())
                    .is_some()
                {
                    return Err(format!("datasets[{d}]: prediction_names were given twice").into());
                }
            }
            let run_id = format!("{run_id}.{}", d * pipelines.len() + p + 1);
            let numbers = &dataset["dataset"];
            let pair = format!("pipelines[{p}] on datasets[{d}]");
            let run = || {
                let written =
                    written_recipe::read(pipeline, record).map_err(RunError::unsupported)?;
                if !is_native(pipeline) {
                    written_recipe::place(written, &mut one)?;
                    if let Some(name) = &names[d] {
                        one.insert("dataset_name".into(), json!(name));
                    }
                    return run_dsl_fields(numbers, one.into(), source_id, library, &run_id);
                }
                let mut numbers = numbers.clone();
                if let Some(name) = &names[d] {
                    numbers["dataset"]["name"] = json!(name);
                }
                one.insert("pipeline".into(), written.record);
                one.insert("dataset".into(), numbers);
                crate::pipeline_workflow::run_pipeline(&one.into(), source_id, library, &run_id)
            };
            let run = at_place(&pair, several, || {
                crate::methods::host::with_same_hosts(run)
            });
            let error = match run {
                Ok(run) => {
                    runs.push(run);
                    continue;
                }
                Err(error) => RunError {
                    message: format!("{pair}: {error}"),
                    ..error
                },
            };
            let Some(summary) = error.operator.as_ref().filter(|_| !error.stopped) else {
                return Err(error);
            };
            texts.push(format!("{pair} ({summary})"));
            failed.push(json!({
                "pipeline": p, "dataset": d, "error": summary, "message": error.message,
            }));
            first.get_or_insert(error);
        }
    }
    if let Some(error) = first.filter(|_| runs.is_empty()) {
        return Err(error);
    }
    let warning = failure_warning("recipe", &texts, runs.len() + failed.len(), runs.len());
    let mut answer = json!({
        "schema": RUNS_SCHEMA, "schema_version": 1, "runs": null, "failed": failed,
        "warnings": Vec::from_iter(warning),
    });
    // `json!` copies a value that it receives, and a record holds the rows of every variant.
    answer["runs"] = runs.into();
    Ok(answer)
}

/// Another name for each dataset that has the name of one before it: the results name the
/// dataset of each row. The second `corn` of a call is `corn_2` when it is its second dataset.
fn distinct_names(datasets: &[Value]) -> Vec<Option<String>> {
    let mut known = BTreeSet::new();
    let names = (1..).zip(datasets).map(|(place, dataset)| {
        let own = dataset["dataset"]["dataset"]["name"].as_str()?;
        let mut name = own.to_string();
        while !known.insert(name.clone()) {
            name += &format!("_{place}");
        }
        (name != own).then_some(name)
    });
    names.collect()
}

fn keys(record: &Value) -> impl Iterator<Item = &str> {
    let fields = record.as_object().into_iter().flat_map(Map::keys);
    fields.map(String::as_str)
}

#[cfg(test)]
#[path = "runs_tests.rs"]
mod tests;

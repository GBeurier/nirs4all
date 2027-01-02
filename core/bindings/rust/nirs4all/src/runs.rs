//! One call that runs several recipes on several datasets, and the error of a run.
//!
//! The request has `datasets`, each one with its `dataset` and its optional `operands`. Give the
//! recipes as `pipelines`, or write `pipeline` as a user does, with a list of steps, a whole
//! recipe, or a list of recipes. Test, scoring and calibration rows beside `datasets` apply to
//! every pair, as what to keep of each run. The answer holds each run, datasets first, and the
//! results of all of them rank together. A pair whose operator fails in cross-validation has its
//! failure in place of a result, and the others go on.
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use dag_ml_core::{failure_warning, DagMlError};
use dag_ml_results::store::{Failure, RunHeader, RunStore};
use serde_json::{json, Map, Value};

use crate::pipeline_workflow::dsl_pipeline::run_recipe;
use crate::request::{Datasets, Request};
use crate::run_options::{at_place, RUN_OPTIONS};
use crate::run_output::{RunOutput, TrainedRun};
#[cfg(not(target_arch = "wasm32"))]
pub use crate::run_watch::RunEvent;
pub use crate::run_watch::{watch, RunWatcher};
use crate::written_recipe::{self, RECIPE_OPTIONS};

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

/// A list of complete recipes. A step can itself contain a list or have a `steps` parameter.
pub fn is_recipe_list(items: &[Value]) -> bool {
    !items.is_empty()
        && items.iter().all(|item| {
            let has = |key: &str| item.get(key).is_some();
            item.is_array()
                || item.as_str().is_some_and(|text| {
                    text.trim_start().starts_with(['[', '{']) || Path::new(text).is_file()
                })
                || (!has("class")
                    && !has("method_id")
                    && ["pipeline", "steps", "schema", "dsl"].into_iter().any(has))
        })
}

/// Open each file once, before running its recipe on the datasets.
pub(crate) fn recipe_item(item: &Value) -> Result<Cow<'_, Value>, String> {
    let Some(text) = item.as_str() else {
        return Ok(Cow::Borrowed(item));
    };
    if text.trim_start().starts_with(['[', '{']) {
        return crate::pipeline_definition::decode_definition(text).map(Cow::Owned);
    }
    #[cfg(not(target_arch = "wasm32"))]
    return written_recipe::document(Path::new(text)).map(Cow::Owned);
    #[cfg(target_arch = "wasm32")]
    Err("A page has no folder for a recipe file: use Node.js".into())
}

/// The fields beside `datasets` that every pair takes.
const SHARED: [&str; 6] = [
    "prediction_names",
    "test_data",
    "score_data",
    "calibration_data",
    "keep_predictions",
    "keep_models",
];

fn is_option(key: &str) -> bool {
    RUN_OPTIONS.contains(&key) || RECIPE_OPTIONS.contains(&key)
}

fn list<'a>(fields: &'a Value, name: &str) -> Result<&'a [Value], String> {
    match fields[name].as_array() {
        Some(items) if !items.is_empty() => Ok(items),
        _ => Err(format!("`{name}` must be a list that is not empty")),
    }
}

/// The recipes of a call, those of its files included.
fn recipes(fields: &Value) -> Result<Vec<Value>, String> {
    let Some(written) = fields.get("pipeline") else {
        return list(fields, "pipelines").map(<[Value]>::to_vec);
    };
    match recipe_item(written)?.into_owned() {
        Value::Array(items) if is_recipe_list(&items) => {
            let read = items.iter().map(|item| Ok(recipe_item(item)?.into_owned()));
            read.collect()
        }
        recipe => Ok(vec![recipe]),
    }
}

fn check_call(fields: &Value, datasets: &[Value]) -> Result<(), String> {
    let recipe_key = match fields.get("pipeline") {
        Some(_) => "pipeline",
        None => "pipelines",
    };
    let of_call = ["datasets", recipe_key, "save_charts", "plots_visible"];
    let is_known = |key: &str| of_call.contains(&key) || SHARED.contains(&key) || is_option(key);
    if let Some(key) = keys(fields).find(|key| !is_known(key)) {
        return Err(format!("`{key}` belongs in an item of `datasets`"));
    }
    let mut items = datasets.iter().enumerate();
    items.try_for_each(|(d, dataset)| check_item(d, dataset, fields))
}

/// What belongs beside `datasets` is not in one of them.
fn check_item(d: usize, dataset: &Value, fields: &Value) -> Result<(), String> {
    if let Some(key) = keys(dataset).find(|key| key.starts_with("pipeline")) {
        return Err(format!("datasets[{d}]: write `{key}` in `pipelines`"));
    }
    if let Some(key) = keys(dataset).find(|key| is_option(key)) {
        return Err(format!("datasets[{d}]: write `{key}` beside `datasets`"));
    }
    let twice = |key: &&str| fields.get(*key).is_some() && dataset.get(*key).is_some();
    match SHARED.iter().copied().find(|key| twice(key)) {
        Some(key) => Err(format!("datasets[{d}]: {key} were given twice")),
        None => Ok(()),
    }
}

/// The request of one pair.
fn request_of(dataset: &Value, name: Option<&String>, request: &Request) -> Request {
    let fields = &request.fields;
    let mut one = dataset.as_object().cloned().unwrap_or_default();
    for key in SHARED {
        one.extend(fields.get(key).map(|value| (key.to_owned(), value.clone())));
    }
    if fields["plots_visible"] == true
        || (fields["save_charts"] == true && !fields["workspace"].is_null())
    {
        one.insert("charts".into(), json!(true));
    }
    one.extend(name.map(|name| ("dataset_name".to_owned(), json!(name))));
    Request {
        fields: one.into(),
        datasets: request.datasets.clone(),
        rows: None,
    }
}

/// Run each recipe of `pipelines` on each dataset of `datasets`. The failure of an operator in
/// cross-validation leaves out its pair, as it does for a variant of one recipe. Recipes with a
/// model and recipes without one have no common result. Every other error stops the call, and so
/// does the first one when no pair worked.
pub(crate) fn run_pairs(
    request: &Request,
    source_id: &str,
    library: &Path,
    run_id: &str,
) -> Result<RunOutput, RunError> {
    let fields = &request.fields;
    let datasets = list(fields, "datasets")?;
    let pipelines = recipes(fields)?;
    check_call(fields, datasets)?;
    let names = distinct_names(datasets, &request.datasets);
    let asked = datasets.iter().zip(&names);
    let asked = asked.map(|(dataset, name)| request_of(dataset, name.as_ref(), request));
    let asked = asked.collect::<Vec<_>>();
    let count = datasets.len() * pipelines.len();
    if let ([asked], [pipeline], true) =
        (&asked[..], &pipelines[..], fields.get("pipeline").is_some())
    {
        let written = written_recipe::read(pipeline, fields).map_err(RunError::unsupported)?;
        let (run, store) = run_recipe(asked, written, None, source_id, library, run_id)?;
        return Ok(RunOutput {
            runs: vec![run],
            stores: vec![Arc::new(store)],
            ..RunOutput::default()
        });
    }
    let (mut output, mut texts) = (RunOutput::default(), Vec::new());
    let (mut with_model, mut first) = (None, None);
    let pairs = asked.iter().enumerate();
    let pairs = pairs.flat_map(|(d, one)| (pipelines.iter().enumerate()).map(move |p| (d, one, p)));
    for (place, (d, asked, (p, pipeline))) in (1..).zip(pairs) {
        let run_id = format!("{run_id}.{place}");
        let pair = format!("pipelines[{p}] on datasets[{d}]");
        let mut header = RunHeader {
            id: run_id.clone(),
            dataset: dataset_of(asked),
            started: crate::clock::now(),
            ..RunHeader::default()
        };
        let run = || {
            let written = written_recipe::read(pipeline, fields).map_err(RunError::unsupported)?;
            let name = written.record["dsl"]["id"].as_str();
            header.name = name.unwrap_or_default().to_owned();
            run_recipe(asked, written, None, source_id, library, &run_id)
        };
        let run = at_place(&pair, count > 1, || {
            crate::methods::host::with_same_hosts(run)
        });
        let error = match run {
            Ok((run, store)) => {
                let scored = run.rows.is_none();
                if *with_model.get_or_insert(scored) != scored {
                    return Err(mixed_recipes(&pair, scored));
                }
                output.runs.push(run);
                output.stores.push(Arc::new(store));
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
        output.failed.push(json!({
            "pipeline": p, "dataset": d, "error": summary, "message": error.message,
        }));
        output.runs.push(TrainedRun::default());
        output.stores.push(Arc::new(failed(header, &error.message)));
        first.get_or_insert(error);
    }
    if let Some(error) = first.filter(|_| texts.len() == count) {
        return Err(error);
    }
    output.warnings = Vec::from_iter(failure_warning(
        "recipe",
        &texts,
        count,
        count - texts.len(),
    ));
    Ok(output)
}

/// The results of a recipe that failed beside others: why, and no model.
fn failed(header: RunHeader, message: &str) -> RunStore {
    RunStore {
        run: RunHeader {
            completed: crate::clock::now(),
            warnings: vec![message.to_owned()],
            ..header
        },
        failures: vec![Failure {
            stage: "recipe".into(),
            message: message.to_owned(),
            ..Failure::default()
        }],
        ..RunStore::default()
    }
}

fn mixed_recipes(pair: &str, scored: bool) -> RunError {
    let (own, other) = match scored {
        true => ("a model", "none"),
        false => ("no model", "one"),
    };
    RunError::unsupported(format!("{pair}: each list inside the list is a complete recipe. This one has {own}, and a recipe before it has {other}. For one recipe write all its steps in one list, as `[scaler, splitter, model]`. To compare recipes give a model to each of them"))
}

/// The name of the dataset of a pair in its results.
fn dataset_of(asked: &Request) -> String {
    let own = asked.dataset("dataset").map(|data| data.name.to_string());
    let given = asked.fields["dataset_name"].as_str().map(str::to_owned);
    given.or(own.ok()).unwrap_or_default()
}

/// Another name for each dataset that has the name of one before it: the results name the
/// dataset of each row. The second `corn` of a call is `corn_2` when it is its second dataset.
fn distinct_names(items: &[Value], datasets: &Datasets) -> Vec<Option<String>> {
    let mut known = BTreeSet::new();
    let names = (1..).zip(items).map(|(place, item)| {
        let own = &datasets.of(&item["dataset"]).ok()?.name;
        let mut name = own.to_string();
        while !known.insert(name.clone()) {
            name += &format!("_{place}");
        }
        (name != **own).then_some(name)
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

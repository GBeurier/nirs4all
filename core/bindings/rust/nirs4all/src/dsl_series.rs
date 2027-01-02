//! Series of variable length. DAG-ML names the first step on such a source, Methods summarizes
//! each series alone, and IO puts the table in place of the series. A summary learns nothing, so
//! no fold learns from another one, and new rows go through the same step before a prediction.
use std::collections::BTreeMap;

use dag_ml_core::{take_first_steps, DagMlError};
use n4m::roles::{manifest_json, run_procedure, FitInputs, ParamValue};
use n4m::{Matrix, MatrixRef};
use nirs4all_io_core::dataset::{CheckedDataset, Dataset, Name, PackedSeries, Source};
use serde_json::{json, Value};

use crate::methods::N4mManifest;
use crate::n4m_roles::recipe_step;

pub(crate) const SUMMARY: &str = "n4m:utilities.ragged_summary";
/// The parameters that the series give.
const OF_THE_DATA: [&str; 4] = ["offsets", "presence", "time_coordinates", "missing_policy"];

/// One row for each series, from the recipe step `step`.
pub(crate) fn summary(series: &PackedSeries, step: &Value) -> Result<Matrix, String> {
    let refused = |error: n4m::Error| error.to_string();
    let context = crate::n4m_roles::context()?;
    let (method, mut params) = recipe_step(&context, step)?;
    let present = series.present.iter().map(|present| i64::from(*present));
    let mut given = vec![
        ("offsets", ParamValue::IntArray(series.offsets.clone())),
        ("presence", ParamValue::IntArray(present.collect())),
    ];
    if let Some(times) = &series.times {
        given.push(("time_coordinates", ParamValue::DoubleArray(times.to_vec())));
    }
    for (name, value) in given {
        params.set(name, &value).map_err(refused)?;
    }
    let (values, width) = (&series.values, series.channels.len());
    let x = MatrixRef::row_major(values.values(), values.len(), width).map_err(refused)?;
    let made = run_procedure(&context, &method, Some(&params), &FitInputs::new(x));
    made.and_then(|made| made.double_matrix("features"))
        .map_err(refused)
}

/// The names of the columns of a summary: the statistics of each channel, then those of the
/// whole series. The name of the duration has its unit, so a model refuses new rows in another one.
fn columns(series: &PackedSeries, params: &Value) -> Result<Vec<Name>, String> {
    const STATISTICS: [&str; 4] = ["mean", "std", "min", "max"];
    let manifest = manifest_json().map_err(|error| error.to_string())?;
    let manifest = N4mManifest::from_json(&manifest).map_err(|error| error.to_string())?;
    let id = SUMMARY.trim_start_matches("n4m:");
    let method = manifest
        .methods
        .iter()
        .find(|method| method.method_id == id);
    let method = method.ok_or_else(|| format!("Methods has no `{SUMMARY}`"))?;
    let asked = |name: &str| {
        let default = || method.param(name)?.default.as_ref();
        params.get(name).or_else(default) == Some(&Value::Bool(true))
    };
    let chosen = params["statistics"].as_array().into_iter().flatten();
    let chosen = chosen.filter_map(|at| STATISTICS.get(at.as_u64()? as usize).copied());
    let mut chosen = chosen.collect::<Vec<_>>();
    if chosen.is_empty() {
        chosen = STATISTICS.to_vec();
    }
    let names = series
        .channels
        .iter()
        .flat_map(|channel| chosen.iter().map(move |name| format!("{channel}:{name}")));
    let whole = ["length", "duration", "presence"].into_iter();
    let whole = whole.filter(|name| asked(&format!("include_{name}")));
    let whole = whole.map(|name| match (name, &series.times, series.unit.as_deref()) {
        ("duration", None, _) => "duration:observations".into(),
        ("duration", Some(_), Some(unit)) => format!("duration:{unit}"),
        // `presence` is the column of `missing_source_policy: zero_with_indicator`.
        ("presence", ..) => "has_series".into(),
        _ => name.to_owned(),
    });
    Ok(names.chain(whole).map(Name::from).collect())
}

/// `step` as `{"class", "params"}`, when it is a summary.
fn as_summary(name: &str, step: &Value) -> Result<Value, String> {
    let step = match step {
        Value::String(class) => json!({"class": class}),
        step => step.clone(),
    };
    if step["class"] != SUMMARY {
        return Err(format!(
            "the series of the source `{name}` have different lengths, so the first step that reads it must be `{SUMMARY}`, which gives one row for each series; the recipe has {step}"
        ));
    }
    let mut given = OF_THE_DATA.iter();
    if let Some(key) = given.find(|key| step["params"].get(**key).is_some()) {
        let detail = match *key {
            "missing_policy" => "write `missing_source_policy` beside `by_source` in the branch",
            _ => "the dataset gives it",
        };
        return Err(format!("`{key}` of `{SUMMARY}`: {detail}"));
    }
    Ok(step)
}

/// `dataset` as the model of `config` reads it: with a table in place of each source of series.
pub(crate) fn tables(dataset: &CheckedDataset, config: &Value) -> Result<CheckedDataset, String> {
    let source_id = config["source_id"].as_str().unwrap_or_default();
    let found = summarized(dataset, &config["pipeline"]["dsl"], source_id)?;
    Ok(found.map_or_else(|| dataset.clone(), |(dataset, ..)| dataset))
}

/// The sources that the recipe can read: the one named `source_id`, or all for an empty name. The
/// only source of a dataset has any name.
fn read<'a>(dataset: &'a Dataset, source_id: &'a str) -> impl Iterator<Item = &'a Source> + 'a {
    let every = source_id.is_empty() || dataset.sources.len() == 1;
    let sources = dataset.sources.iter();
    sources.filter(move |source| every || *source.name == *source_id)
}

/// Whether the recipe can read a series: the one named `source_id`, or any for an empty name.
pub(crate) fn has_series(dataset: &CheckedDataset, source_id: &str) -> bool {
    read(dataset, source_id).any(Source::is_series)
}

/// A dataset with tables, the recipe without the steps that made them, and each source without
/// such a step, with the refusal of a recipe that reads it.
type Summarized = (CheckedDataset, Value, Vec<(String, String)>);

/// The dataset with a table in place of each source of series, and the recipe `dsl` without the
/// steps that made these tables. None without such a source. An empty `source_id` reads every
/// source. The Methods runtime is configured. The table of a source without a step has zeros: a
/// recipe that reads it is refused.
pub(crate) fn summarized(
    dataset: &CheckedDataset,
    dsl: &Value,
    source_id: &str,
) -> Result<Option<Summarized>, String> {
    if !has_series(dataset, source_id) {
        return Ok(None);
    }
    let names = read(dataset, source_id).map(|source| &*source.name);
    let names = names.collect::<Vec<_>>();
    let series = read(dataset, source_id).filter(|source| source.is_series());
    let series = series.map(|source| &*source.name).collect::<Vec<_>>();
    let (steps, left, without_step) = steps_of(dsl, &names, &series)?;
    let mut sources = dataset.sources.clone();
    for source in &mut sources {
        let Some(step) = steps.get(&*source.name) else {
            continue;
        };
        let is_read = !without_step.iter().any(|(name, _)| **name == *source.name);
        *source = table(source, step, is_read)?;
    }
    Ok(Some((dataset.with_sources(sources)?, left, without_step)))
}

/// The step that summarizes each source, by its name, then the two last parts of [`Summarized`].
type Steps = (BTreeMap<String, Value>, Value, Vec<(String, String)>);

/// Take the first step on each of the sources `series` out of the recipe, which reads `names`.
fn steps_of(dsl: &Value, names: &[&str], series: &[&str]) -> Result<Steps, String> {
    let refusal = |error: DagMlError| {
        format!("the series of a source have different lengths, so `{SUMMARY}` reads them first: {error}")
    };
    match take_first_steps(dsl, names, series) {
        Ok((steps, left)) => return Ok((steps, left, Vec::new())),
        Err(error) if names.len() == 1 => return Err(refusal(error)),
        Err(_) => {}
    }
    let (mut steps, mut left, mut without_step) = (BTreeMap::new(), dsl.clone(), Vec::new());
    for &name in series {
        match take_first_steps(&left, names, &[name]) {
            Ok((step, others)) => {
                steps.extend(step);
                left = others;
            }
            Err(error) => {
                steps.insert(name.to_owned(), json!(SUMMARY));
                without_step.push((name.to_owned(), refusal(error)));
            }
        }
    }
    // A summary that stays is written for other sources too.
    if let Some((_, refusal)) = without_step.first() {
        if left.to_string().contains(SUMMARY) {
            return Err(refusal.clone());
        }
    }
    Ok((steps, left, without_step))
}

/// The table that `step` makes of a source of series, or zeros for a source that no step reads. An
/// absent sample stays absent, and the merge of the sources decides about it.
fn table(source: &Source, step: &Value, is_read: bool) -> Result<Source, String> {
    let name = &source.name;
    let mut step = as_summary(name, step)?;
    let series = source.series()?;
    let columns = columns(&series, &step["params"])?;
    let (rows, width) = (series.present.len(), columns.len());
    // Methods needs one observation, and the samples of these rows can all lack their series.
    let made = if series.values.is_empty() || !is_read {
        vec![0.0; rows * width]
    } else {
        if !step["params"].is_object() {
            step["params"] = json!({});
        }
        step["params"]["missing_policy"] = json!("zero_with_indicator");
        let made = summary(&series, &step);
        let made = made.map_err(|error| format!("the source `{name}`: {error}"))?;
        if width != made.cols {
            return Err(format!(
                "the source `{name}`: a summary has {} columns, not {width}",
                made.cols
            ));
        }
        made.data
    };
    let made = dag_ml_core::Matrix::new(made, rows);
    source.as_table(columns, made.ok_or("a summary has one line for each row")?)
}

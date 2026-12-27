//! Series of variable length. DAG-ML names the first step on such a source, Methods summarizes
//! each series alone, and IO puts the table in place of the series. A summary learns nothing, so
//! no fold learns from another one, and new rows go through the same step before a prediction.
use std::borrow::Cow;
use std::collections::BTreeMap;

use dag_ml_core::{take_first_steps, DagMlError};
use n4m::roles::{manifest_json, run_procedure, FitInputs, ParamValue};
use n4m::{Context, Matrix, MatrixRef};
use nirs4all_io_core::public_dataset::normalize_dataset;
use nirs4all_io_core::series::{is_series, write_table, PackedSeries};
use serde_json::{json, Value};

use crate::methods::N4mManifest;
use crate::n4m_roles::recipe_step;

pub(crate) const SUMMARY: &str = "n4m:utilities.ragged_summary";
/// The parameters that the series give.
const OF_THE_DATA: [&str; 4] = ["offsets", "presence", "time_coordinates", "missing_policy"];

/// One row for each series, from the recipe step `step`.
pub(crate) fn summary(series: &PackedSeries, step: &Value) -> Result<Matrix, String> {
    let refused = |error: n4m::Error| error.to_string();
    let context = Context::new().map_err(refused)?;
    let (method, mut params) = recipe_step(&context, step)?;
    let present = series.present.iter().map(|present| i64::from(*present));
    let mut given = vec![
        ("offsets", ParamValue::IntArray(series.offsets.clone())),
        ("presence", ParamValue::IntArray(present.collect())),
    ];
    if let Some(times) = &series.times {
        given.push(("time_coordinates", ParamValue::DoubleArray(times.clone())));
    }
    for (name, value) in given {
        params.set(name, &value).map_err(refused)?;
    }
    let width = series.channels.len();
    let rows = series.values.len() / width.max(1);
    let x = MatrixRef::row_major(&series.values, rows, width).map_err(refused)?;
    let made = run_procedure(&context, &method, Some(&params), &FitInputs::new(x));
    made.and_then(|made| made.double_matrix("features"))
        .map_err(refused)
}

/// The names of the columns of a summary: the statistics of each channel, then those of the
/// whole series. The name of the duration has its unit, so a model refuses new rows in another one.
fn columns(series: &PackedSeries, unit: &Value, params: &Value) -> Result<Vec<String>, String> {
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
    let whole = whole.map(|name| match (name, &series.times, unit.as_str()) {
        ("duration", None, _) => "duration:observations".into(),
        ("duration", Some(_), Some(unit)) => format!("duration:{unit}"),
        // `presence` is the column of `missing_source_policy: zero_with_indicator`.
        ("presence", ..) => "has_series".into(),
        _ => name.to_owned(),
    });
    Ok(names.chain(whole).collect())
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
pub(crate) fn tables<'a>(dataset: &'a Value, config: &Value) -> Result<Cow<'a, Value>, String> {
    let source_id = config["source_id"].as_str().unwrap_or_default();
    let found = summarized(dataset, &config["pipeline"]["dsl"], source_id)?;
    Ok(found.map_or(Cow::Borrowed(dataset), |(record, ..)| Cow::Owned(record)))
}

/// Whether the recipe can read a series: the one named `source_id`, or any for an empty name.
pub(crate) fn has_series(dataset: &Value, source_id: &str) -> bool {
    let sources = dataset["dataset"]["sources"].as_array();
    let sources = sources.map_or(&[][..], Vec::as_slice);
    let every = source_id.is_empty() || sources.len() == 1;
    let mut read = sources
        .iter()
        .filter(|source| every || source["name"] == source_id);
    read.any(is_series)
}

/// A dataset with tables, the recipe without the steps that made them, and each source without
/// such a step, with the refusal of a recipe that reads it.
type Summarized = (Value, Value, Vec<(String, String)>);

/// The dataset with a table in place of each source of series, and the recipe `dsl` without the
/// steps that made these tables. None without such a source. An empty `source_id` reads every
/// source. The Methods runtime is configured. The table of a source without a step has zeros: a
/// recipe that reads it is refused.
pub(crate) fn summarized(
    dataset: &Value,
    dsl: &Value,
    source_id: &str,
) -> Result<Option<Summarized>, String> {
    if !has_series(dataset, source_id) {
        return Ok(None);
    }
    let mut record = normalize_dataset(dataset)?;
    let sources = record["dataset"]["sources"].as_array();
    let sources = sources.map_or(&[][..], Vec::as_slice);
    let every = source_id.is_empty() || sources.len() == 1;
    let read = sources
        .iter()
        .filter(|source| every || source["name"] == source_id);
    let read = read.map(|source| {
        (
            source["name"].as_str().unwrap_or_default(),
            is_series(source),
        )
    });
    let (names, series): (Vec<_>, Vec<_>) = read.unzip();
    let series = names.iter().zip(series).filter(|(_, series)| *series);
    let series = series.map(|(name, _)| *name).collect::<Vec<_>>();
    let refusal = |error: DagMlError| {
        format!("the series of a source have different lengths, so `{SUMMARY}` reads them first: {error}")
    };
    let mut without_step = Vec::new();
    let (steps, left) = match take_first_steps(dsl, &names, &series) {
        Err(_) if names.len() > 1 => {
            let (mut steps, mut left) = (BTreeMap::new(), dsl.clone());
            for name in series {
                match take_first_steps(&left, &names, &[name]) {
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
            (steps, left)
        }
        found => found.map_err(refusal)?,
    };
    let sources = record["dataset"]["sources"].as_array_mut();
    for source in sources.into_iter().flatten() {
        let name = source["name"].as_str().unwrap_or_default();
        let Some(step) = steps.get(name) else {
            continue;
        };
        let mut step = as_summary(name, step)?;
        let packed = PackedSeries::of(source)?;
        let columns = columns(&packed, &source["time_unit"], &step["params"])?;
        if !step["params"].is_object() {
            step["params"] = json!({});
        }
        // An absent sample keeps its mark, and the merge of the sources decides about it.
        step["params"]["missing_policy"] = json!("zero_with_indicator");
        // Methods needs one observation, and the samples of these rows can all lack their series.
        if packed.values.is_empty() || without_step.iter().any(|(other, _)| other == name) {
            write_table(
                source,
                &columns,
                &vec![0.0; packed.present.len() * columns.len()],
            );
            continue;
        }
        let table = summary(&packed, &step);
        let table = table.map_err(|error| format!("the source `{name}`: {error}"))?;
        if columns.len() != table.cols {
            return Err(format!(
                "the source `{name}`: a summary has {} columns, not {}",
                table.cols,
                columns.len()
            ));
        }
        write_table(source, &columns, &table.data);
    }
    Ok(Some((record, left, without_step)))
}

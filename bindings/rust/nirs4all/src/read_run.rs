//! What a host reads in the answer of `pipeline-run`, whose text it keeps as it is: the results
//! of one or several runs, and the final model of one row of them.
use serde_json::{json, Value};

use crate::results_read::read_results;

/// The records of the runs of an answer: those of `runs`, or the record itself.
fn records(answer: &Value) -> Vec<&Value> {
    match answer["runs"].as_array() {
        Some(runs) => runs.iter().collect(),
        None => vec![answer],
    }
}

/// The classes of the final model of `run`, in the order of its probabilities: names, or numbers.
/// A regression has none. A model of several targets gives one list for each.
fn classes(run: &Value) -> Vec<Value> {
    let package = &run["package"];
    let output = package["output_bindings"]
        .as_array()
        .and_then(|all| all.last());
    let names = output.and_then(|output| output["class_labels"].as_array());
    let numbers = &package["template"]["campaign"]["metadata"]["class_values"];
    let whole = |number: &Value| match number.as_f64() {
        Some(value) if value.fract() == 0.0 && value.abs() < 2f64.powi(53) => json!(value as i64),
        _ => number.clone(),
    };
    let of_target = |(target, names): (usize, &Value)| match names.as_array() {
        Some(names) if !names.is_empty() => names.clone(),
        _ => numbers[target]
            .as_array()
            .into_iter()
            .flatten()
            .map(whole)
            .collect(),
    };
    let targets = names.into_iter().flatten().enumerate().map(of_target);
    let mut targets: Vec<Vec<Value>> = targets.collect();
    match targets.len() {
        0 => Vec::new(),
        1 => targets.remove(0),
        _ => targets.into_iter().map(Value::from).collect(),
    }
}

/// The answer of [`read_results`] for `answer`, one run or several. `notes` also has the recipes
/// that failed beside the others, in `failed`, and says it first in `warnings`. `classes` are
/// those of the final model, and `steps` its steps before the models.
pub fn read_run(answer: &Value, request: &Value) -> Result<Vec<Value>, String> {
    let records = records(answer);
    if ["classes", "steps"]
        .iter()
        .any(|name| request["name"] == *name)
    {
        let best;
        let run = match records.as_slice() {
            [run] => *run,
            _ => {
                best = final_model(answer, None)?;
                &best
            }
        };
        return match request["name"] == "steps" {
            true => crate::pipeline_workflow::pipeline_steps::pipeline_steps(run),
            false => Ok(vec![json!({ "classes": classes(run) })]),
        };
    }
    if records.iter().any(|run| run["results"].is_null()) {
        return Err(
            "only a run of a recipe in the DAG-ML DSL has results: write `schema` and `dsl`".into(),
        );
    }
    let results = Value::from_iter(records.into_iter().map(|run| run["results"].clone()));
    let mut rows = read_results(&results, request)?;
    if request["name"] == "notes" {
        let list = |name: &str| answer[name].as_array().cloned().unwrap_or_default();
        let mut warnings = match answer["runs"].is_null() {
            true => Vec::new(),
            false => list("warnings"),
        };
        warnings.extend(
            rows[0]["warnings"]
                .as_array()
                .into_iter()
                .flatten()
                .cloned(),
        );
        rows[0]["warnings"] = json!(warnings);
        rows[0]["failed"] = json!(list("failed"));
    }
    Ok(rows)
}

/// The record of the final model of the pipeline that `row` of the results names. Without a
/// row, the run of the best model, with its other refitted pipelines. A row with a `run_id` alone
/// names a run.
pub fn final_model(answer: &Value, row: Option<&Value>) -> Result<Value, String> {
    let runs = records(answer);
    if let (None, [run]) = (row, runs.as_slice()) {
        return Ok((*run).clone());
    }
    let best = match row {
        Some(_) => Value::Null,
        None => {
            let mut found = read_run(answer, &json!({"name": "best"}))?[0].take();
            match found["final"].take() {
                Value::Null => found["cv"].take(),
                last => last,
            }
        }
    };
    let wanted = row.unwrap_or(&best);
    let of_run = |run: &&&Value| run["results"]["manifest"]["run_id"] == wanted["run_id"];
    let run = runs.iter().find(of_run);
    if row.is_none() || wanted["variant_id"].is_null() {
        let run = run.ok_or("no run has this `run_id`, or no run has a score")?;
        return Ok((**run).clone());
    }
    let mut first = run.map_or(Value::Null, |run| (**run).clone());
    let others = first
        .as_object_mut()
        .and_then(|run| run.remove("other_refits"));
    let others = others.as_ref().and_then(Value::as_array);
    let mut models = std::iter::once(&first).chain(others.into_iter().flatten());
    let model = models.find(|model| {
        let outcome = &model["training_outcome"];
        !model["package"].is_null()
            && outcome["selected_variant_id"] == wanted["variant_id"]
            && outcome["outputs"][0]["binding"]["node_id"] == wanted["model_id"]
    });
    model.cloned().ok_or_else(|| {
        let name = wanted["model_name"].as_str().unwrap_or("the model");
        format!(
            "`{name}` of this row has no final model of its own. A run refits its best pipeline, \
             and several with `\"refit\": {{\"top_k\": 3}}`."
        )
    })
}

#[cfg(test)]
#[path = "read_run_tests.rs"]
mod tests;

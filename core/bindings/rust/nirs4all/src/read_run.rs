//! What a host reads in the answer of `run`, whose text it keeps as it is: the results
//! of one or several runs, and the final model of one row of them.
use std::collections::BTreeSet;

use dag_ml_core::{without_states, GraphSpec, NodeId};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::results_read::read_results;
use crate::run_result::REFIT;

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

/// A saved run has the graph of each refit, even without the table of results.
fn fitted_description(run: &Value, id: &str) -> Option<Value> {
    let graph = GraphSpec::deserialize(&run["package"]["template"]["graph"]).ok()?;
    let node = graph.nodes.iter().find(|node| node.id.as_str() == id)?;
    crate::run_result::models(&graph, [&node.id], &Value::Null).remove(id)
}

/// The name of the output, including a join or a base model selected by row.
pub(crate) fn model_name(run: &Value) -> String {
    let output = &run["package"]["output_bindings"][0]["node_id"];
    let Some(id) = output.as_str() else {
        return String::new();
    };
    if let Some(name) = run["results"]["manifest"]["run"]["models"][id]["name"].as_str() {
        return name.into();
    }
    fitted_description(run, id)
        .and_then(|model| model["name"].as_str().map(str::to_owned))
        .unwrap_or_default()
}

/// The public results command reads a live model or stored results.
pub fn results(mut input: Value) -> Result<Value, String> {
    let request = input
        .get_mut("request")
        .map(Value::take)
        .unwrap_or_else(|| json!({}));
    answer(request, |request| match input.get("model") {
        Some(run) => read_run(run, request),
        None => read_results(&input["results"], request),
    })
}

/// The command and an in-process reader give the same answer.
pub fn answer(
    mut request: Value,
    read: impl FnOnce(&Value) -> Result<Vec<Value>, String>,
) -> Result<Value, String> {
    request
        .as_object_mut()
        .ok_or("give the results options as an object")?
        .entry("name")
        .or_insert(json!("top"));
    if matches!(request["name"].as_str(), Some("top" | "query")) && request["arrays"].is_null() {
        request["arrays"] = json!(true);
    }
    for key in ["group_by", "by", "metrics"] {
        if request[key].is_string() {
            request[key] = Value::Array(vec![request[key].take()]);
        }
    }
    let mut rows = read(&request)?;
    Ok(match request["name"].as_str() {
        Some("classes") => rows[0]["classes"].take(),
        Some("best" | "notes" | "validate") => rows.remove(0),
        _ => Value::Array(rows),
    })
}

/// The answer of [`read_results`] for `answer`, one run or several. `notes` also has the recipes
/// that failed beside the others, in `failed`, and says it first in `warnings`. `classes` are
/// those of the final model, and `steps` its steps before the models.
pub fn read_run(answer: &Value, request: &Value) -> Result<Vec<Value>, String> {
    let records = records(answer);
    if request["name"] == "choices" {
        let models = records.into_iter().flat_map(|run| {
            std::iter::once(run).chain(run["other_refits"].as_array().into_iter().flatten())
        });
        return Ok(models
            .filter_map(|model| model["training_outcome"]["diagnostics"]["choices"].as_array())
            .flatten()
            .cloned()
            .collect());
    }
    if ["classes", "steps", "model_name"]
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
        return match request["name"].as_str() {
            Some("model_name") => Ok(vec![json!({"model_name":model_name(run)})]),
            Some("steps") => crate::pipeline_workflow::pipeline_steps::pipeline_steps(run),
            _ => Ok(vec![json!({ "classes": classes(run) })]),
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

/// Resolve a list only for an operation on one model. Results read every run.
pub(crate) fn select_run(model: &mut Value) -> Result<(), String> {
    if model.get("runs").is_some() {
        *model = final_model(model, None)?;
    }
    Ok(())
}

/// The record of the final model of the pipeline that `row` of the results names. Without a
/// row, the run of the best model, with its other refitted pipelines. A row with a `run_id` alone
/// names a run. A model whose predictions another one reads keeps the complete recipe. A row of
/// one fold is refused, unless the run has no other fold: nothing else has its validation score.
pub fn final_model(answer: &Value, row: Option<&Value>) -> Result<Value, String> {
    let runs = records(answer);
    if let (None, [run]) = (row, runs.as_slice()) {
        return Ok((*run).clone());
    }
    let best = match row {
        Some(_) => Value::Null,
        None => {
            let mut found = read_run(answer, &json!({"name": "best","with_scope":true}))?[0].take();
            let scope = found["scope"].take();
            found[scope.as_str().unwrap()].take()
        }
    };
    let wanted = row.unwrap_or(&best);
    let run = runs
        .into_iter()
        .find(|run| run["training_outcome"]["run_id"] == wanted["run_id"]);
    if row.is_none() || wanted["variant_id"].is_null() {
        return run
            .cloned()
            .ok_or_else(|| "no run has this `run_id`, or no run has a score".into());
    }
    let first = run.unwrap_or(&Value::Null);
    let reports = first["training_outcome"]["score_set"]["reports"].as_array();
    let mut reports = reports
        .into_iter()
        .flatten()
        .filter(|r| r["level"] == "sample" && r["partition"] != "train_pool");
    let of_one = |name: &str| ![REFIT, "avg", "w_avg", "macro"].contains(&name);
    let fold = wanted["fold_id"].as_str().unwrap_or(REFIT);
    let fold = fold.strip_suffix("_agg").unwrap_or(fold);
    let folds = reports.clone().filter_map(|r| r["fold_id"].as_str());
    let folds = BTreeSet::from_iter(folds.filter(|name| of_one(name)));
    if of_one(fold) && (folds.len() > 1 || fold.contains('.')) {
        return Err(format!(
            "this row is the model of the fold `{fold}` alone, and a run keeps no model of a single \
             fold. Take the row `{REFIT}` or `avg` of this pipeline: its model learned every \
             training row"
        ));
    }
    let others = first["other_refits"].as_array();
    let models = std::iter::once(first).chain(others.into_iter().flatten());
    let models = models.filter(|model| {
        !model["package"].is_null()
            && model["training_outcome"]["selected_variant_id"] == wanted["variant_id"]
    });
    let named = wanted["model_id"].as_str().unwrap_or_default();
    let last =
        |model: &&Value| model["training_outcome"]["outputs"][0]["binding"]["node_id"] == named;
    let mut selected = models.clone().find(last).cloned();
    if selected.is_none() && reports.any(|r| r["producer_node"] == named) {
        for model in models {
            let Some(facts) = fitted_description(model, named) else {
                continue;
            };
            // A group answers with the other groups. A base of a stack answers alone.
            if facts["group_of"] == model["training_outcome"]["outputs"][0]["binding"]["node_id"] {
                selected = Some(model.clone());
                break;
            }
            if facts["feeds_model"] == true {
                selected = Some(with_output(model, named)?);
                break;
            }
        }
    }
    let mut model = selected.ok_or_else(|| {
        let name = wanted["model_name"].as_str().unwrap_or("the model");
        format!(
            "`{name}` of this row has no final model of its own. A run refits its best pipeline, \
             and several with `\"refit\": {{\"top_k\": 3}}`."
        )
    })?;
    model.as_object_mut().unwrap().remove("other_refits");
    Ok(model)
}

/// The model that answers in the record `model`, when another model of its recipe is the last one.
pub(crate) fn inner_output(model: &Value) -> Option<&str> {
    let package = &model["package"];
    let inner = package["run_output_bindings"].as_array()?.first();
    inner.and(package["output_bindings"][0]["node_id"].as_str())
}

/// The record `model` with the answer of its model `node`, for new rows and in its file.
pub(crate) fn with_output(model: &Value, node: &str) -> Result<Value, String> {
    let (_, package) = crate::run_states::trained(model)?;
    let node = NodeId::new(node).map_err(|error| error.to_string())?;
    let package = package.with_output(&node);
    let package = package.map_err(|error| error.to_string())?;
    let mut model = model.clone();
    model["package"] = without_states(|| json!(package));
    Ok(model)
}

#[cfg(test)]
#[path = "read_run_tests.rs"]
mod tests;

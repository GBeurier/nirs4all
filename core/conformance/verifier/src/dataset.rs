//! The checks of the scenarios on datasets: no model, or one that only shows what it learned.

use crate::values::{close, equal, flat, list, push, push_same, strings, Checks};
use serde_json::{json, Value};
use std::path::Path;

/// The record of a table against the cells of its file, column by column.
pub fn check_table(fit: &Value, file: &Path, spec: &Value, checks: &mut Checks) {
    let text = std::fs::read_to_string(file)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", file.display()));
    let mut rows = text.lines().map(|line| line.split(';').collect::<Vec<_>>());
    let header = rows.next().unwrap_or_default();
    let rows: Vec<Vec<&str>> = rows.collect();
    let column = |name: &str| {
        let place = header
            .iter()
            .position(|own| *own == name)
            .unwrap_or_else(|| panic!("the file has no column {name}"));
        rows.iter().map(|row| row[place]).collect::<Vec<_>>()
    };
    let cells = |name: &str| {
        column(name)
            .iter()
            .map(|cell| cell.parse::<f64>().ok())
            .collect::<Vec<_>>()
    };
    let (data, features) = (&fit["dataset"]["dataset"], strings(&spec["features"]));
    let source = &data["sources"][0];
    push(
        checks,
        "dataset.features",
        source["feature_names"] == spec["features"],
        source["feature_names"].to_string(),
    );
    let columns: Vec<_> = features.iter().map(|name| cells(name)).collect();
    let expected: Vec<Option<f64>> = (0..rows.len())
        .flat_map(|row| columns.iter().map(move |column| column[row]))
        .collect();
    push(
        checks,
        "dataset.values",
        flat(&source["array"]["values"]) == expected,
        format!("{} cells", expected.len()),
    );
    let target = cells(spec["target"].as_str().unwrap_or(""));
    push(
        checks,
        "dataset.targets",
        flat(&data["y"]["values"]) == target,
        data["y"]["values"].to_string(),
    );
    let metadata = strings(&spec["metadata"])
        .into_iter()
        .map(|name| (name.clone(), json!(column(&name))));
    push(
        checks,
        "dataset.metadata",
        data["metadata"] == Value::Object(metadata.collect()),
        data["metadata"].to_string(),
    );
    let (found, wanted) = (strings(&fit["warnings"]), strings(&spec["warnings"]));
    let said = found.len() == wanted.len()
        && wanted
            .iter()
            .all(|want| found.iter().any(|one| one.contains(want)));
    push(checks, "dataset.warnings", said, format!("{found:?}"));
}

/// The columns of each step, against those of the scenario.
pub fn check_columns(fit: &Value, spec: &Value, checks: &mut Checks) {
    let named = |rows: &Value| {
        let one = |row: &Value| {
            [
                "step", "sources", "variants", "branch", "reads", "gives", "refusal",
            ]
            .map(|name| row[name].clone())
        };
        rows.as_array()
            .into_iter()
            .flatten()
            .map(one)
            .collect::<Vec<_>>()
    };
    push(
        checks,
        "columns.steps",
        named(&fit["steps"]) == named(&spec["steps"]),
        fit["steps"].to_string(),
    );
    push(
        checks,
        "columns.refusal",
        fit["refusal"] == spec["refusal"],
        fit["refusal"].to_string(),
    );
}

/// Keep the same tolerances against the definition and between hosts.
pub fn differences(expect: &Value, found: &Value, want: &Value, diffs: &mut Vec<String>) {
    let atol = expect["cross_host"]["numeric_atol"].as_f64().unwrap();
    let spectra = expect["spectra"].as_array().unwrap();
    for key in expect["answers"].as_object().unwrap().keys() {
        let tolerance = if spectra.contains(&json!(key)) {
            atol
        } else {
            0.0
        };
        match (found["fit"].get(key), want["fit"].get(key)) {
            (Some(value), Some(expected)) => equal(value, expected, tolerance, key, diffs),
            _ => diffs.push(format!("missing answer {key}")),
        }
    }
    equal(&found["replay"], &want["replay"], atol, "rmse", diffs);
}

/// The records of the forms of one dataset: their schema or their refusal, their targets, and the
/// scores of a model that learned them.
pub fn check_records(scenario: &Value, observation: &Value, checks: &mut Checks) {
    let (recipe, expect) = (&scenario["recipe"], &scenario["expect"]);
    let atol = expect["cross_host"]["numeric_atol"].as_f64().unwrap();
    for (name, case) in recipe["cases"].as_object().unwrap() {
        let record = &observation["fit"][name];
        if let Some(scores) = expect.get("scores") {
            let found = &observation["replay"][name];
            push(
                checks,
                &format!("dataset.{name}.scores"),
                close(found, scores, atol),
                found.to_string(),
            );
        }
        if case["append"] == true {
            let more = &recipe["append"];
            let more = list(&more["a"]).iter().zip(list(&more["b"]));
            let rows = list(&recipe["y"])
                .iter()
                .cloned()
                .chain(more.map(|(a, b)| json!([a, b])));
            let targets = &record["dataset"]["y"]["values"];
            push_same(
                checks,
                &format!("dataset.{name}.targets"),
                targets,
                &rows.collect(),
                0.0,
            );
        }
        let (check, found, want) = match case.get("refusal") {
            Some(reason) => (
                format!("dataset.{name}.refusal"),
                &record["refusal"],
                reason.clone(),
            ),
            None => {
                let version = case["version"].as_u64().unwrap_or(1);
                (
                    format!("dataset.{name}"),
                    &record["schema"],
                    json!(format!("nirs4all.dataset.v{version}")),
                )
            }
        };
        push(checks, &check, *found == want, found.to_string());
    }
}

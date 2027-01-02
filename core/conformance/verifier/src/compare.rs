//! The results of several hosts for one scenario.

use crate::calls;
use crate::dataset;
use crate::results::Results;
use crate::values::{equal, list, read_json, read_scenario};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

/// What must be identical for every host of one scenario.
fn projection(scenario: &Value, path: &Path, observation: &Value) -> Value {
    let (fit, replay) = (&observation["fit"], &observation["replay"]);
    match scenario["route"].as_str() {
        Some("native" | "host" | "fold-cv") => {
            let results = Results::of(fit);
            let mut out = results.comparable();
            out["retrain"] = match &observation["retrain"] {
                Value::Null => Value::Null,
                answers => Results::of(answers).comparable(),
            };
            out["replay"] = replay.clone();
            // The workspaces of the other languages are checked by `check`.
            if !scenario["expect"]["workspace"].is_null() {
                out["replay"] = Value::Null;
            }
            let chosen = results.chosen().unwrap_or("");
            let facts = results.provenance.find("model", chosen);
            for field in list(&scenario["expect"]["cross_host"]["fields"]) {
                let field = field.as_str().unwrap_or("");
                let found = facts.map_or(&Value::Null, |line| results.provenance.cell(line, field));
                out[field] = found.clone();
            }
            out
        }
        Some("calls") => calls::comparable(scenario, path, fit),
        // The names of the dataset and of its file in the warnings belong to the host.
        Some("dataset") => {
            let data = &fit["dataset"]["dataset"];
            let fields = [
                "sources",
                "y",
                "target_names",
                "metadata",
                "sample_ids",
                "partitions",
            ];
            let fields = fields.map(|field| (field.to_owned(), data[field].clone()));
            Value::Object(Map::from_iter(fields))
        }
        Some("native-conformal") => {
            json!({"prediction": fit["prediction"], "metrics": fit["metrics"]})
        }
        _ => json!({"fit": fit, "replay": replay}),
    }
}

pub fn compare(scenario_path: &Path, observations: &[PathBuf]) -> (Value, bool) {
    let scenario = read_scenario(scenario_path);
    let atol = scenario["expect"]["cross_host"]["numeric_atol"]
        .as_f64()
        .unwrap_or(0.0);
    let all = observations.iter().map(|path| read_json(path));
    let all: Vec<Value> = all.filter(|one| one["status"] != "skipped").collect();
    if scenario["expect"]["outcome"] != "run" {
        // Refusals carry no result to compare; every host must refuse.
        let refused = all.iter().filter(|one| one["status"] == "refused").count();
        let ok = refused == all.len() && refused > 0;
        let found = json!({"scenario": scenario["id"], "hosts": all.len(), "equivalent": ok, "refused": refused, "pairs": []});
        return (found, ok);
    }
    // A host with a declared gap or difference is judged by `check`, not compared. Every other
    // host must have run.
    let compared = |one: &Value| {
        let host = &scenario["hosts"][one["host"].as_str().unwrap_or("")];
        host["pending"].is_null() && host["difference"].is_null()
    };
    let loaded: Vec<Value> = all.into_iter().filter(compared).collect();
    let mut rows = Vec::new();
    let ran = loaded.iter().all(|one| one["status"] == "ok");
    let mut ok = observations.len() >= 2 && !loaded.is_empty() && ran;
    if let Some(first) = loaded.first() {
        let reference = projection(&scenario, scenario_path, first);
        for other in &loaded[1..] {
            let mut diffs = Vec::new();
            let found = projection(&scenario, scenario_path, other);
            if scenario["route"] == "dataset-calls" {
                dataset::differences(&scenario["expect"], &found, &reference, &mut diffs);
            } else {
                equal(&reference, &found, atol, "", &mut diffs);
            }
            ok &= diffs.is_empty();
            diffs.truncate(8);
            rows.push(
                json!({"reference": first["host"], "host": other["host"], "differences": diffs}),
            );
        }
    }
    (
        json!({"scenario": scenario["id"], "hosts": loaded.len(), "equivalent": ok, "pairs": rows}),
        ok,
    )
}

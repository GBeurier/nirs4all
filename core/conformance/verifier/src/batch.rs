//! The checks of a call that gives several runs or several final models.

use crate::results::Results;
use crate::values::{close, list, number, push, push_same, read_json, strings, Checks};
use serde_json::{json, Value};
use std::path::Path;

pub fn check(observation: &Value, spec: &Value, folder: &Path, checks: &mut Checks) {
    let answers = &observation["fit"];
    let results = Results::of(answers);
    let (runs, searches) = (&results.runs, &results.searches);
    // The names of the runs, or their number.
    let names: Value = runs.column("name").into_iter().cloned().collect();
    let found = match spec["runs"].is_array() {
        true => names,
        false => json!(runs.lines().len()),
    };
    push_same(checks, "batch.runs", &found, &spec["runs"], 0.0);
    let candidates = results.candidates();
    let of_run = |line: usize| -> Vec<&str> {
        let own = candidates.iter().copied();
        own.filter(|id| results.field(id, "run") == runs.cell(line, "run"))
            .collect()
    };
    if let Some(count) = spec.get("models") {
        let each = runs.lines().all(|line| !of_run(line).is_empty());
        push(
            checks,
            "batch.models",
            json!(candidates.len()) == *count && each,
            format!("{candidates:?}"),
        );
    }
    if let Some(scores) = spec["best"].as_object() {
        let best = results.ranking.text(0, "id").unwrap_or("");
        for (name, want) in scores {
            let found = json!(results.score(best, name));
            push(
                checks,
                &format!("batch.best.{name}"),
                close(&found, want, 1e-12),
                found.to_string(),
            );
        }
    }
    if let Some(step) = spec["diagram"].as_str() {
        let found = observation["replay"].to_string().contains(step);
        push(checks, "batch.diagram", found, step);
    }
    if let Some(targets) = spec.get("targets") {
        for id in &candidates {
            // A host gives the name of each target, or its record.
            let found = list(&results.facts(id)["targets"]).iter();
            let found = found.map(|one| one.get("name").unwrap_or(one).clone());
            push_same(checks, "batch.targets", &found.collect(), targets, 0.0);
        }
    }
    for line in runs.lines() {
        let run = runs.text(line, "run");
        if let Some(count) = spec.get("trials") {
            let own = searches
                .lines()
                .filter(|trial| searches.text(*trial, "run") == run);
            let own: Vec<usize> = own.collect();
            let scored = own
                .iter()
                .all(|trial| searches.number(*trial, "score").is_some());
            // The trials of one search have the numbers 1, 2…
            let one = own
                .iter()
                .enumerate()
                .all(|(at, trial)| searches.number(*trial, "trial") == Some(at as f64 + 1.0));
            let detail = format!("{} trials", own.len());
            push(
                checks,
                &format!("batch.{line}.trials"),
                one && scored && json!(own.len()) == *count,
                detail,
            );
        }
        let own = of_run(line);
        let is_final = |id: &&str| results.field(id, "refitted") == true;
        if spec["refit"] == false {
            push(
                checks,
                &format!("batch.{line}.refit"),
                !own.iter().any(is_final),
                "",
            );
        }
        if spec["refits"].is_array() {
            // The place of a model in the recipe, and the score that made it a final model.
            let found = own.iter().enumerate().filter(|(_, id)| is_final(id));
            let found = found.map(|(place, id)| json!({"model": place, "selected_by": results.field(id, "selected_by")}));
            push_same(
                checks,
                &format!("batch.{line}.refits"),
                &found.collect(),
                &spec["refits"],
                0.0,
            );
        }
    }
    if let Some(path) = spec["rows"].as_str() {
        let want = read_json(&folder.join(path));
        let atol = number(&spec["atol"]).unwrap_or(0.0);
        let blocks = list(&answers["transformed"]);
        push(
            checks,
            "batch.transformed",
            blocks.len() == 1,
            format!("{} tables", blocks.len()),
        );
        let block = blocks.first().unwrap_or(&Value::Null);
        for (name, found) in [("training", block), ("held_out", &block["held_out"])] {
            let ids = strings(&found["sample_ids"]) == strings(&want[name]["sample_ids"]);
            push(
                checks,
                &format!("batch.{name}.sample_ids"),
                ids,
                found["sample_ids"].to_string(),
            );
            push_same(
                checks,
                &format!("batch.{name}.values"),
                &found["values"],
                &want[name]["values"],
                atol,
            );
        }
    }
}

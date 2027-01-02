//! Judges the observations that the runners write for the shared scenarios.
//!
//!   n4t-verify plan    <scenario.yaml>
//!   n4t-verify check   <scenario.yaml> <observation.json>
//!   n4t-verify compare <scenario.yaml> <observation.json>...
//!
//! It computes every metric, fold and rank again from the rows of an observation, and uses no
//! code of the programs under test.

mod batch;
mod calls;
mod compare;
mod conformal;
mod data;
mod dataset;
mod folds;
mod metrics;
mod plan;
mod results;
mod run;
mod table;
mod values;

use crate::data::{check_dataset, labels, native_anchor, training_rows, Partition};
use crate::results::Results;
use crate::run::Judge;
use crate::values::{
    close, list, push, push_same, read_json, read_scenario, relative, short, strings, Checks,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// The words that the refusal of one host must have: the same for every host, or one text for
/// each host with a `default`.
fn host_text<'a>(value: &'a Value, host: &str) -> Option<&'a str> {
    let own = || value.get(host).or_else(|| value.get("default"));
    value.as_str().or_else(|| own().and_then(Value::as_str))
}

/// A known gap of one host, declared under `hosts.<host>.pending`. The run must show exactly the
/// declared symptom: a refusal that contains `refused`, or failures of the checks whose names
/// start with those of `failing`, and of no other. A gap that closes, or that changes shape,
/// fails the scenario.
fn host_pending(rule: &Value, status: &str, message: &str, checks: &Checks) -> (bool, String) {
    if let Some(want) = rule["refused"].as_str() {
        return (
            status == "refused" && message.contains(want),
            message.to_owned(),
        );
    }
    let prefixes = strings(&rule["failing"]);
    let failed = checks.iter().filter(|check| check["ok"] == false);
    let failed: Vec<&str> = failed.filter_map(|check| check["check"].as_str()).collect();
    let explained = failed
        .iter()
        .all(|name| prefixes.iter().any(|own| name.starts_with(own.as_str())));
    let seen = |own: &String| failed.iter().any(|name| name.starts_with(own.as_str()));
    let all_seen = !prefixes.is_empty() && prefixes.iter().all(seen);
    (
        status == "ok" && explained && all_seen,
        format!("failed checks {failed:?}"),
    )
}

fn verdict(scenario_path: &Path, observation_path: &Path) -> (Value, bool) {
    let scenario = read_scenario(scenario_path);
    let observation = read_json(observation_path);
    let text = |key: &str| observation[key].as_str().unwrap_or("");
    let (host, status, message) = (text("host"), text("status"), text("message"));
    let mut checks = Checks::new();
    let own = observation["scenario"] == scenario["id"];
    push(&mut checks, "observation.scenario", own, text("scenario"));
    let pending = &scenario["hosts"][host]["pending"];
    let outcome = &scenario["expect"]["outcome"];
    // A host can run what the others refuse, as an operator of its own language.
    let own_outcome = &scenario["hosts"][host]["difference"]["outcome"];
    let refuses = |want: &Value| {
        let want = host_text(want, host);
        status == "refused" && want.is_some_and(|want| message.contains(want))
    };
    let name = if !pending.is_null() {
        if status == "ok" {
            check_scenario(&scenario, scenario_path, &observation, &mut checks);
        }
        let (ok, detail) = host_pending(pending, status, message, &checks);
        // The failures that the gap explains are in the detail.
        checks.retain(|check| check["ok"] == true || !ok);
        push(&mut checks, "host.pending", ok, detail);
        "pending"
    } else if let Some(gap) = outcome.get("pending") {
        push(
            &mut checks,
            "pending.refusal",
            refuses(&gap["refused"]),
            message,
        );
        "pending"
    } else if outcome.get("refused").is_some() && own_outcome == "run" {
        push(&mut checks, "outcome.run", status == "ok", message);
        "pass"
    } else if let Some(want) = outcome.get("refused") {
        push(&mut checks, "refusal.message", refuses(want), message);
        "pass"
    } else if status != "ok" {
        push(&mut checks, "outcome.run", false, message);
        "pass"
    } else {
        check_scenario(&scenario, scenario_path, &observation, &mut checks);
        "pass"
    };
    let ok = checks.iter().all(|check| check["ok"] == true);
    let name = if ok { name } else { "fail" };
    (
        json!({"scenario": scenario["id"], "host": host, "verdict": name, "checks": checks}),
        ok,
    )
}

fn check_scenario(scenario: &Value, path: &Path, observation: &Value, checks: &mut Checks) {
    let (expect, recipe) = (&scenario["expect"], &scenario["recipe"]);
    let fit = &observation["fit"];
    let atol = expect["cross_host"]["numeric_atol"].as_f64().unwrap_or(0.0);
    let input = |value: &Value| relative(path, value).map_or(Value::Null, |path| read_json(&path));
    // A host with a declared difference has its own expected values.
    let host = observation["host"].as_str().unwrap_or("");
    let own = &scenario["hosts"][host]["difference"]["anchor"];
    let anchor = || {
        input(if own.is_null() {
            &expect["anchor"]
        } else {
            own
        })
    };
    match scenario["route"].as_str() {
        Some("native") if !expect["batch"].is_null() => {
            batch::check(
                observation,
                &expect["batch"],
                path.parent().unwrap(),
                checks,
            );
        }
        Some("native") => check_native(scenario, anchor(), &input, observation, checks),
        Some("calls") => calls::check(scenario, path, fit, checks),
        Some("fold-cv") | Some("host") => {
            let (data, list) = (input(&scenario["data"]), input(&scenario["folds"]));
            folds::check(
                observation,
                &anchor(),
                &data,
                &list,
                &expect["folds"],
                checks,
            );
        }
        Some("conformal-rows") => {
            let data = input(&scenario["data"]);
            conformal::check_rows(
                observation,
                recipe,
                &data,
                &expect["conformal_rows"],
                checks,
            );
        }
        Some("native-conformal") => {
            let (calibration, query) = (input(&scenario["calibration"]), input(&scenario["query"]));
            conformal::check_model(
                fit,
                &anchor(),
                recipe,
                &calibration,
                &query,
                &expect["conformal"],
                checks,
            );
        }
        Some("native-robustness") => {
            let same = !fit["mode"].is_null() && fit["mode"] == recipe["mode"];
            push(checks, "robustness.mode", same, short(&fit["mode"]));
            let anchor = anchor();
            push(
                checks,
                "robustness.fields",
                values::members(&anchor).next().is_some(),
                "",
            );
            for (path, want) in values::members(&anchor) {
                let found = fit.pointer(path).unwrap_or(&Value::Null);
                let detail = format!("expected {want}, got {found}");
                push(checks, path, close(found, want, 1e-10), detail);
            }
        }
        Some("dataset-calls") => {
            let want = json!({"fit": expect["answers"], "replay": expect["rmse"]});
            let mut diffs = Vec::new();
            dataset::differences(expect, observation, &want, &mut diffs);
            push(checks, "dataset.calls", diffs.is_empty(), diffs.join(", "));
        }
        Some("dataset-records") => dataset::check_records(scenario, observation, checks),
        // The only route whose data is a file of a user.
        Some("dataset") => {
            let file = relative(path, &scenario["data"]).unwrap_or_default();
            dataset::check_table(fit, &file, &expect["dataset"], checks);
        }
        Some("columns") => dataset::check_columns(fit, &expect["columns"], checks),
        Some("importance") => push_same(checks, "importance", fit, &expect["profiles"], atol),
        Some("workspace-rows") => push_same(checks, "workspace.rows", fit, &expect["rows"], atol),
        Some("workspace-record") => {
            push_same(
                checks,
                "workspace.result",
                fit,
                &input(&scenario["data"]),
                0.0,
            );
        }
        _ => push(
            checks,
            "route",
            false,
            format!("unknown route {}", scenario["route"]),
        ),
    }
}

/// A recipe that one call runs on one dataset.
fn check_native(
    scenario: &Value,
    anchor: Value,
    input: &dyn Fn(&Value) -> Value,
    observation: &Value,
    checks: &mut Checks,
) {
    let (expect, fit) = (&scenario["expect"], &observation["fit"]);
    // One row for each sample, when the recipe puts the repeated rows of `data` side by side.
    let samples = &scenario["sample_rows"];
    let mut data = input(if samples.is_null() {
        &scenario["data"]
    } else {
        samples
    });
    data["listed_folds"] = input(&scenario["folds"])["folds"].take();
    let anchor = native_anchor(anchor, &input(&scenario["query"]));
    let judge = |answers| Judge::new(answers, &anchor, &data, labels(&data), &expect["fit_scope"]);
    let own = judge(fit);
    own.check(expect, checks);
    if expect["preview"] == true {
        let preview = list(&observation["replay"]["folds"]).iter();
        let preview = preview.map(|fold| {
            let rows = |key: &str| strings(&fold[key]).into_iter().collect::<data::Ids>();
            let name = fold["fold_id"].as_str().unwrap_or("").to_owned();
            (
                name,
                rows("train_sample_ids"),
                rows("validation_sample_ids"),
            )
        });
        let split = own.results.split().into_iter();
        let split: Vec<_> = split
            .map(|fold| (fold.name, fold.learned, fold.predicted))
            .collect();
        let ok = !split.is_empty() && preview.eq(split.iter().cloned());
        push(checks, "preview.folds", ok, short(&observation["replay"]));
    }
    if !expect["dataset"].is_null() {
        check_dataset(&observation["dataset"], &data, checks);
    }
    if !expect["replay"].is_null() {
        own.check_replay(&observation["replay"], &expect["replay"], checks);
    }
    if !expect["workspace"].is_null() {
        let host = observation["host"].as_str().unwrap_or("");
        check_workspaces(&own.results, &observation["replay"], host, scenario, checks);
    }
    let again = &expect["retrain"];
    if again["same_folds"] == true {
        let mut found = Checks::new();
        judge(&observation["retrain"]).check(expect, &mut found);
        for mut check in found {
            check["check"] = json!(format!("retrain.{}", check["check"].as_str().unwrap_or("")));
            checks.push(check);
        }
    } else if !again.is_null() {
        let new = input(&scenario["retrain_data"]);
        check_retrain(
            &own.results,
            &observation["retrain"],
            [&data, &new],
            again,
            checks,
        );
    }
}

/// Training again on data where only the rows outside the training changed gives the same models
/// and the same predictions of the folds.
fn check_retrain(
    before: &Results<'_>,
    after: &Value,
    data: [&Value; 2],
    spec: &Value,
    checks: &mut Checks,
) {
    let atol = spec["atol"].as_f64().unwrap_or(0.0);
    let [old, new] = data;
    let ok = old["dataset"] != new["dataset"]
        && training_rows(old) == training_rows(new)
        && Partition::declared(old).excluded == Partition::declared(new).excluded;
    push(checks, "retrain.only_excluded_rows_differ", ok, "");
    let after = Results::of(after);
    // The run read the new data: a copy of the first results is no training.
    let dataset = |results: &Results<'_>| results.provenance.cell(0, "dataset_id").clone();
    let ids = [dataset(before), dataset(&after)];
    let ok = ids.iter().all(Value::is_string) && ids[0] != ids[1];
    push(checks, "retrain.reads_new_data", ok, format!("{ids:?}"));
    let refitted = after.field(after.chosen().unwrap_or(""), "refitted");
    push(
        checks,
        "retrain.refitted",
        refitted == true,
        refitted.to_string(),
    );
    // The predictions and the scores of the test rows follow their new values.
    let (before, after) = (
        before.comparable_without("test"),
        after.comparable_without("test"),
    );
    for name in strings(&spec["invariant"]) {
        let (old, new) = (&before[&name], &after[&name]);
        let some = values::members(old).any(|(_, cells)| !list(cells).is_empty());
        push(checks, &format!("retrain.has.{name}"), some, "");
        push_same(checks, &format!("retrain.invariant.{name}"), new, old, atol);
    }
}

/// Every workspace holds the same finished run and the same recipe, whichever language wrote it.
fn check_workspaces(
    own: &Results<'_>,
    read: &Value,
    host: &str,
    scenario: &Value,
    checks: &mut Checks,
) {
    let atol = scenario["expect"]["workspace"]["atol"]
        .as_f64()
        .unwrap_or(0.0);
    push(checks, "workspace.own", read[host].is_object(), host);
    let want = own.comparable();
    for (writer, found) in values::members(read) {
        let check = |name: &str| format!("workspace.{writer}.{name}");
        let results = Results::of(&found["results"]);
        let runs = &results.runs;
        let ok = runs.lines().len() == 1 && runs.text(0, "status") == Some("finished");
        push(
            checks,
            &check("runs"),
            ok,
            format!("{} runs", runs.lines().len()),
        );
        let dates = [runs.text(0, "started"), runs.text(0, "completed")];
        let ok = dates[0].is_some() && dates[0] <= dates[1];
        push(checks, &check("dates"), ok, format!("{dates:?}"));
        let results = results.comparable();
        for name in ["scores", "predictions", "average", "ranking"] {
            push_same(checks, &check(name), &results[name], &want[name], atol);
        }
        let recipe = found["recipe"].get("recipe").unwrap_or(&found["recipe"]);
        push_same(checks, &check("recipe"), recipe, &scenario["recipe"], 0.0);
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let paths: Vec<PathBuf> = args.iter().skip(2).map(PathBuf::from).collect();
    let (output, ok) = match (args.get(1).map(String::as_str), &paths[..]) {
        (Some("plan"), [scenario]) => (plan::plan(scenario), true),
        (Some("check"), [scenario, observation]) => verdict(scenario, observation),
        (Some("compare"), [scenario, observations @ ..]) if !observations.is_empty() => {
            compare::compare(scenario, observations)
        }
        _ => {
            eprintln!("usage: n4t-verify plan <scenario> | check <scenario> <observation> | compare <scenario> <observation>...");
            return ExitCode::from(2);
        }
    };
    println!("{output}");
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

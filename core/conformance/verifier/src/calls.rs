//! The answers of the steps of a scenario `calls`.

use crate::values::{lacks, members, push, read_json, relative, Checks};
use serde_json::{Map, Value};
use std::path::Path;

/// The expected answers: those of the anchor and those of the scenario.
fn expected(scenario: &Value, path: &Path) -> Map<String, Value> {
    let expect = &scenario["expect"];
    let anchor = relative(path, &expect["anchor"]).map_or(Value::Null, |path| read_json(&path));
    let all = members(&anchor["answers"]).chain(members(&expect["answers"]));
    all.map(|(name, want)| (name.clone(), want.clone()))
        .collect()
}

pub fn check(scenario: &Value, path: &Path, fit: &Value, checks: &mut Checks) {
    let atol = scenario["expect"]["atol"].as_f64().unwrap_or(0.0);
    let expected = expected(scenario, path);
    push(checks, "answers", !expected.is_empty(), String::new());
    for (name, want) in &expected {
        let mut diffs = Vec::new();
        match (fit.get(name), want["refused"].as_str()) {
            (None, _) => diffs.push("absent".into()),
            (Some(found), Some(text)) => {
                if !found.as_str().is_some_and(|found| found.contains(text)) {
                    diffs.push(format!("no refusal with `{text}`: {found}"));
                }
            }
            (Some(found), None) => lacks(found, want, atol, name, &mut diffs),
        }
        diffs.truncate(6);
        let name = format!("answers.{name}");
        push(checks, &name, diffs.is_empty(), diffs.join("; "));
    }
}

/// The part of the answers that the scenario expects: the other columns name the run of each host.
pub fn comparable(scenario: &Value, path: &Path, fit: &Value) -> Value {
    let expected = expected(scenario, path);
    let own = expected
        .iter()
        .filter(|(_, want)| want["refused"].is_null());
    let own = own.map(|(name, want)| (name.clone(), part(&fit[name], want)));
    Value::Object(own.collect())
}

fn part(found: &Value, want: &Value) -> Value {
    match want {
        Value::Object(want) => {
            let own = want.iter();
            let own = own.map(|(key, want)| (key.clone(), part(&found[key], want)));
            Value::Object(own.collect())
        }
        _ => found.clone(),
    }
}

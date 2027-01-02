//! What a runner reads of a scenario.

use crate::values::{read_scenario, relative, strings};
use serde_json::{json, Map, Value};
use std::path::Path;

/// The columns of the table of models that the checks read.
const COLUMNS: [&str; 16] = [
    "id",
    "name",
    "role",
    "operator",
    "params",
    "dataset",
    "run",
    "task",
    "variant",
    "state",
    "refitted",
    "chosen",
    "selected_by",
    "n_features",
    "n_train",
    "n_excluded",
];

fn api() -> Value {
    serde_yaml::from_str(include_str!("../../api.yaml")).unwrap()
}

/// The names of the arguments of a function or of a method.
fn arguments(signature: &Value) -> Vec<String> {
    let all = strings(signature).into_iter();
    all.map(|one| one.split(':').next().unwrap().to_owned())
        .collect()
}

// Positional hosts use the argument order of the public table. The first argument
// tells each host whether to pass the current dataset or call a package function.
fn dataset_calls(recipe: &mut Value) {
    let api = api();
    for step in recipe["steps"].as_array_mut().unwrap() {
        let name = step["call"].as_str().unwrap();
        let function = &api["functions"][name];
        let names = arguments(&function["arguments"]);
        let first = names[0].clone();
        let skipped = usize::from(["data", "datasets"].contains(&first.as_str()));
        let given = step["args"].as_object().unwrap();
        let names = names.iter().skip(skipped).take(given.len());
        assert!(names.eq(given.keys()), "arguments of {name}");
        step["first"] = json!(first);
        step["result"] = function["result"].clone();
    }
}

/// Give each link of each step the question that it asks Core, for a host without these objects.
fn object_calls(recipe: &mut Value) {
    let api = api();
    let mut kinds = Map::from_iter([("results".to_owned(), json!("Results"))]);
    for step in recipe["steps"].as_array_mut().unwrap() {
        let mut kind = match step["call"].as_str() {
            Some(name) => api["functions"][name]["result"].clone(),
            None => kinds[step["from"].as_str().unwrap()].clone(),
        };
        let chain = step.get_mut("chain").and_then(Value::as_array_mut);
        for link in chain.into_iter().flatten() {
            let (object, name) = (
                kind.as_str().unwrap(),
                link["name"].as_str().unwrap().to_owned(),
            );
            if link["args"].is_null() {
                let property = &api["objects"][object]["properties"][&name];
                assert!(!property.is_null(), "{object} has no property {name}");
                kind = property[0].clone();
                link["result"] = kind.clone();
                continue;
            }
            let member = &api["objects"][object]["methods"][&name];
            assert!(!member.is_null(), "{object} has no method {name}");
            let given = link["args"].as_object().cloned().unwrap_or_default();
            let known = arguments(&member["arguments"]);
            for key in given.keys() {
                assert!(known.contains(key), "{object}.{name} has no argument {key}");
            }
            for word in ["ask", "select"] {
                if let Some(question) = member.get(word) {
                    link[word] = filled(question, &given);
                }
            }
            kind = member["result"].clone();
            link["result"] = kind.clone();
        }
        step["result"] = kind.clone();
        if let Some(name) = step.get("keep").and_then(Value::as_str) {
            kinds.insert(name.to_owned(), kind);
        }
    }
}

/// A question of the table with the arguments of a call in their places. An argument that the
/// call does not give has no member.
fn filled(question: &Value, given: &Map<String, Value>) -> Value {
    let members = question.as_object().into_iter().flatten();
    let members = members.filter_map(|(key, value)| match value.as_str() {
        _ if ["what", "op"].contains(&key.as_str()) => Some((key.clone(), value.clone())),
        Some(name) => Some((key.clone(), given.get(name)?.clone())),
        None => {
            let names = strings(value).into_iter();
            let values: Option<Value> = names.map(|name| given.get(&name).cloned()).collect();
            Some((key.clone(), values?))
        }
    });
    Value::Object(members.collect())
}

pub fn plan(scenario_path: &Path) -> Value {
    let mut scenario = read_scenario(scenario_path);
    match scenario["route"].as_str() {
        Some("dataset-calls") => dataset_calls(&mut scenario["recipe"]),
        Some("calls") => object_calls(&mut scenario["recipe"]),
        _ => {}
    }
    let mut plan = json!({
        "id": scenario["id"],
        "route": scenario["route"],
        "operations": scenario["operations"],
        "recipe": scenario["recipe"],
        "columns": COLUMNS,
    });
    for key in [
        "data",
        // A dataset configuration whose files the host reads in place of `data`.
        "dataset_files",
        "query",
        // The query as a dataset record.
        "query_record",
        "operands",
        // A list of folds of the user.
        "folds",
        "retrain_data",
        // A recipe in a JSON or YAML file, passed by its path.
        "recipe_file",
        // The calibration rows.
        "calibration",
    ] {
        let path = relative(scenario_path, &scenario[key]);
        plan[key] = json!(path.map(|path| path.display().to_string()));
    }
    plan["hosts"] = scenario
        .get("hosts")
        .cloned()
        .unwrap_or(json!({"default": "run"}));
    plan
}

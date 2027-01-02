//! A recipe as a user writes it, and the record that DAG-ML reads.
//!
//! A user writes a list of steps, or an object with this list under `pipeline` or `steps`. The
//! object can also have `name`, `description`, `random_state`, `refit`, `selection`, `tuning` and
//! `generation`. A run can give some of them beside the recipe, in the place of those of the
//! recipe, and `tuning` option by option. The record has the steps under `dsl`.
use serde_json::{json, Map, Value};

/// What a request can give beside its recipe.
pub(crate) const RECIPE_OPTIONS: [&str; 5] =
    ["name", "random_state", "refit", "selection", "tuning"];
/// The parts of a record beside `dsl`.
const BESIDE: [&str; 4] = ["refit", "selection", "tuning", "generation"];
/// The options of a search for the file of its trials.
const STUDY: [&str; 3] = ["storage", "study_name", "resume"];
const NO_STEPS: &str =
    "a recipe is a list of steps, or an object with this list under `pipeline` or `steps`";

/// The recipe of a run, and the file of the trials of its `tuning` or `finetune_params`.
#[derive(Debug)]
pub(crate) struct WrittenRecipe {
    pub(crate) record: Value,
    pub(crate) study: Option<Value>,
}

/// A file in JSON or YAML.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn document(path: &std::path::Path) -> Result<Value, String> {
    let named = |error: &dyn std::fmt::Display| format!("{}: {error}", path.display());
    let written = std::fs::read_to_string(path).map_err(|error| named(&error))?;
    let read = crate::pipeline_definition::decode_definition(&written);
    read.map_err(|error| named(&error))
}

/// The fields of a run on one dataset, without the numbers of the dataset, with the recipe that
/// DAG-ML reads.
pub(crate) fn place(written: WrittenRecipe, fields: &mut Map<String, Value>) -> Result<(), String> {
    for name in RECIPE_OPTIONS {
        fields.remove(name);
    }
    fields.insert("pipeline".into(), written.record);
    let Some(study) = written.study else {
        return Ok(());
    };
    let before = fields.insert("search_checkpoint".into(), study);
    match before.is_none_or(|before| before.is_null()) {
        true => Ok(()),
        false => Err("`search_checkpoint` and the `storage` of `tuning` both name the file of the trials: give one of them".into()),
    }
}

fn says_something(value: &Value) -> bool {
    !(value.is_null() || value == "")
}

/// `refit: true` is what a run does without the option.
fn is_default(name: &str, value: &Value) -> bool {
    name == "refit" && *value == true
}

/// Read `recipe` with the [`RECIPE_OPTIONS`] of `request`.
pub(crate) fn read(recipe: &Value, request: &Value) -> Result<WrittenRecipe, String> {
    let given = RECIPE_OPTIONS.iter().filter_map(|name| {
        let value = request.get(name).filter(|value| says_something(value))?;
        let empty = *name == "refit" && value.as_array().is_some_and(Vec::is_empty);
        Some((
            *name,
            if empty {
                Value::Bool(false)
            } else {
                value.clone()
            },
        ))
    });
    let given = given.collect::<Vec<_>>();
    let mut own = Vec::new();
    let mut record = record_of(recipe, &mut own)?;
    let own = own.into_iter().map(|option| (option, true));
    for ((name, value), of_the_recipe) in own.chain(given.into_iter().map(|option| (option, false)))
    {
        let dsl = &mut record["dsl"];
        if let (Value::Array(steps), "name" | "random_state") = (&mut *dsl, name) {
            *dsl = json!({"pipeline": steps});
        }
        let (place, key) = match name {
            "name" => (dsl, "id"),
            "random_state" => (dsl, "root_seed"),
            name => (&mut record, name),
        };
        let place = place.as_object_mut().ok_or(NO_STEPS)?;
        if let (Some(Value::Object(before)), "tuning", Value::Object(over)) =
            (place.get_mut(key), key, &value)
        {
            before.extend(over.clone());
            continue;
        }
        match place.get(key).filter(|before| !before.is_null()) {
            Some(before) if of_the_recipe && *before != value => {
                return Err(format!(
                    "`{name}` is given twice, as {before} and as {value}: write it once"
                ))
            }
            _ => place.insert(key.into(), value),
        };
    }
    if let Some(tuning) = record.get_mut("tuning").and_then(Value::as_object_mut) {
        if let Some(jobs) = tuning.remove("n_jobs") {
            if jobs.as_f64() != Some(1.0) {
                return Err("Core does not take the option `n_jobs` of `tuning`. Give `n_jobs` to the run to train folds together.".into());
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    name_trained_files(&mut record["dsl"], true)?;
    let mut study = take_study(&mut record["tuning"], "tuning")?;
    take_step_studies(&mut record["dsl"], &mut study)?;
    let fields = record.as_object_mut().ok_or(NO_STEPS)?;
    fields.retain(|name, value| name == "dsl" || !(value.is_null() || is_default(name, value)));
    Ok(WrittenRecipe { record, study })
}

/// The keys of a step whose values are no operators.
#[cfg(not(target_arch = "wasm32"))]
const NO_OPERATORS: [&str; 10] = [
    "params",
    "model_params",
    "train_params",
    "finetune_params",
    "refit_params",
    "tuning",
    "name",
    "id",
    "description",
    "metadata",
];

/// Write the operator of each trained file: `"model.onnx"`, or `{"file": "model.onnx"}`. Alone in a
/// list of steps (`step`), it is a model.
#[cfg(not(target_arch = "wasm32"))]
fn name_trained_files(value: &mut Value, step: bool) -> Result<(), String> {
    use crate::methods::file_host;
    let file = match &*value {
        Value::Object(fields) if fields.len() == 1 => fields.get("file"),
        other => Some(other),
    };
    let file = file.and_then(Value::as_str).map(str::to_owned);
    let named = file.and_then(|file| Some((file_host::reader(&file)?, file)));
    if let Some((class, file)) = named {
        let (_, sha256) = file_host::read_file(&file)?;
        let name = std::path::Path::new(&file).file_name();
        let name = name.map(|name| name.to_string_lossy().into_owned());
        let operator =
            json!({"class": class, "params": {"file": file, "name": name, "sha256": sha256}});
        *value = if step {
            json!({"model": operator})
        } else {
            operator
        };
        return Ok(());
    }
    match value {
        Value::Array(items) => items
            .iter_mut()
            .try_for_each(|item| name_trained_files(item, step)),
        Value::Object(fields) => fields
            .iter_mut()
            .filter(|(name, _)| !NO_OPERATORS.contains(&name.as_str()))
            .try_for_each(|(name, item)| match item {
                // The names of the branches are those of the user.
                Value::Object(branches) if step && name == "branch" => branches
                    .values_mut()
                    .try_for_each(|steps| name_trained_files(steps, true)),
                _ => {
                    let steps = ["pipeline", "steps", "branch", "_or_", "_chain_"];
                    name_trained_files(item, step && steps.contains(&name.as_str()))
                }
            }),
        _ => Ok(()),
    }
}

/// The steps of a recipe, as a list.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn steps(recipe: &Value) -> Result<Value, String> {
    let mut dsl = record_of(recipe, &mut Vec::new())?["dsl"].take();
    Ok(match dsl.as_object_mut() {
        Some(fields) => ["pipeline", "steps"]
            .iter()
            .find_map(|name| fields.remove(*name))
            .ok_or(NO_STEPS)?,
        None => dsl,
    })
}

/// The record of a recipe. Its own `name` and `random_state` go to the options `given`.
fn record_of(recipe: &Value, given: &mut Vec<(&str, Value)>) -> Result<Value, String> {
    let mut root = match recipe {
        Value::Array(_) => Map::from_iter([("pipeline".to_owned(), recipe.clone())]),
        Value::Object(fields)
            if ["schema", "dsl"]
                .iter()
                .any(|key| fields.contains_key(*key)) =>
        {
            let mut record = recipe.clone();
            if record["schema"].is_null() {
                record["schema"] = dag_ml_core::DSL_TRAINING_RECIPE_SCHEMA.into();
            }
            return Ok(record);
        }
        Value::Object(fields) => match (
            fields.contains_key("pipeline"),
            fields.contains_key("steps"),
        ) {
            (true, true) => {
                return Err(
                    "a recipe has its steps under `pipeline` or under `steps`, not both".into(),
                )
            }
            (false, false)
                if ["class", "method_id", "model"]
                    .iter()
                    .any(|key| fields.contains_key(*key)) =>
            {
                Map::from_iter([("pipeline".to_owned(), json!([recipe]))])
            }
            (false, false) => return Err(NO_STEPS.into()),
            _ => fields.clone(),
        },
        _ => return Err(NO_STEPS.into()),
    };
    let steps = root.remove("steps").or_else(|| root.remove("pipeline"));
    let Some(mut steps) = steps.filter(Value::is_array) else {
        return Err(NO_STEPS.into());
    };
    strip_comments_in_place(&mut steps);
    if let Some(steps) = steps.as_array_mut() {
        steps.retain(|step| !step.is_null());
    }
    for remark in ["_comment", "description"] {
        root.remove(remark);
    }
    let mut record = json!({"schema": dag_ml_core::DSL_TRAINING_RECIPE_SCHEMA});
    for name in BESIDE {
        if let Some(value) = root.remove(name) {
            record[name] = value;
        }
    }
    for name in ["name", "random_state"] {
        if let Some(value) = root.remove(name).filter(says_something) {
            given.push((name, value));
        }
    }
    root.insert("pipeline".into(), steps);
    record["dsl"] = root.into();
    Ok(record)
}

/// Remove the remarks `_comment`, and the steps that hold nothing else.
pub(crate) fn strip_comments_in_place(value: &mut Value) {
    match value {
        Value::Array(items) => {
            items.retain(|item| !is_comment_step(item));
            for item in items {
                strip_comments_in_place(item);
            }
        }
        Value::Object(map) => {
            map.remove("_comment");
            for item in map.values_mut() {
                strip_comments_in_place(item);
            }
        }
        _ => {}
    }
}

fn is_comment_step(value: &Value) -> bool {
    matches!(value, Value::Object(map) if map.len() == 1 && map.contains_key("_comment"))
}

/// Whether a step has `finetune_params`.
pub(crate) fn has_finetune_params(steps: &Value) -> bool {
    match steps {
        Value::Array(items) => items.iter().any(has_finetune_params),
        Value::Object(fields) => fields.iter().any(|(name, value)| {
            (name == "finetune_params" && !value.is_null())
                || (name != "params" && has_finetune_params(value))
        }),
        _ => false,
    }
}

/// Take the options of the file of the trials out of the `finetune_params` of each step.
fn take_step_studies(steps: &mut Value, found: &mut Option<Value>) -> Result<(), String> {
    match steps {
        Value::Array(items) => items
            .iter_mut()
            .try_for_each(|item| take_step_studies(item, found)),
        Value::Object(fields) => fields.iter_mut().try_for_each(|(name, value)| {
            if name == "params" {
                return Ok(());
            }
            if name != "finetune_params" {
                return take_step_studies(value, found);
            }
            let Some(own) = take_study(value, name)? else {
                return Ok(());
            };
            match found.replace(own.clone()).filter(|before| *before != own) {
                None => Ok(()),
                Some(_) => Err("the searches of one recipe have the same `storage`, `study_name` and `resume`: each search has its own file there".into()),
            }
        }),
        _ => Ok(()),
    }
}

/// Take the options of the file of the trials out of those of a search.
fn take_study(search: &mut Value, key: &str) -> Result<Option<Value>, String> {
    let Some(options) = search.as_object_mut() else {
        return Ok(None);
    };
    let study = STUDY.iter().filter_map(|name| options.remove_entry(*name));
    let study = study.filter(|(_, value)| !value.is_null() && *value != false);
    let study = Map::from_iter(study);
    match study.keys().next() {
        Some(name) if !study.contains_key("storage") => Err(format!(
            "`{name}` of `{key}` needs `storage`, the folder that keeps the trials"
        )),
        first => Ok(first.is_some().then(|| study.clone().into())),
    }
}

#[cfg(test)]
#[path = "written_recipe_tests.rs"]
mod tests;

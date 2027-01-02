//! The commands of the Core program that a page runs: the same functions, with the bytes of a
//! `.n4a` file in place of its path.
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use js_sys::{Array, Function, Uint8Array};
use serde_json::{json, Value};
use wasm_bindgen::prelude::*;

use crate::bridge::n4a_owner_native::ModelFile;
use crate::conformal_rows::{ConformalRequest, PredictionCalibration};
use crate::n4a::{open_owned_n4a_bytes, N4aMemoryBudget};
use crate::n4a_owner_portable::n4a_container_view;
use crate::pipeline_workflow::dsl_pipeline::operator_choices;
use crate::pipeline_workflow::dsl_sources::training_columns;
use crate::pipeline_workflow::pipeline_columns;
use crate::runs::{watch, RunError, RunWatcher};
use crate::{charts, conformal, robustness_page};
use crate::{dataset_read, procedure_charts, procedure_page};
use crate::{pipeline_robustness, pipeline_uncertainty};

/// The files of a page cross as byte arrays, beside the usual dataset request.
#[wasm_bindgen]
pub fn dataset_files(
    request: &str,
    names: Vec<String>,
    bytes: Vec<Uint8Array>,
) -> Result<String, JsError> {
    let mut files = std::collections::HashMap::new();
    for (name, data) in names.into_iter().zip(bytes) {
        if files
            .insert(std::path::PathBuf::from(&name), data.to_vec())
            .is_some()
        {
            return Err(JsError::new(&format!("Two files have the name `{name}`")));
        }
    }
    let (mut answer, warnings) =
        dataset_read::read_with_files(serde_json::from_str(request)?, files)
            .map_err(|error| JsError::new(&error))?;
    answer["warnings"] = json!(warnings);
    Ok(answer.to_string())
}

/// Modules to load before a synchronous call: those of the operators, which DAG-ML identifies, and
/// those of the metrics. A parameter, a column name or a cell can never import a module.
#[wasm_bindgen]
pub fn javascript_operators(request: &str) -> Result<Vec<String>, JsError> {
    let mut input: Value = serde_json::from_str(request)?;
    let mut names = std::collections::BTreeSet::new();
    metrics(&input, "", &mut names);
    let mut collect = |item: &mut Value| {
        let name = item.get("class").unwrap_or(item).as_str();
        if let Some(name) = name.and_then(|s| s.strip_prefix("javascript:")) {
            names.insert(name.to_owned());
        }
        Ok::<_, JsError>(())
    };
    let mut tuning = input.get_mut("tuning").map(Value::take);
    let mut visit = |recipe: &mut Value| {
        let mut own = recipe.get_mut("tuning").map(Value::take);
        let dsl = if recipe.get("dsl").is_some() {
            &mut recipe["dsl"]
        } else {
            recipe
        };
        for options in own.iter_mut().chain(tuning.iter_mut()) {
            for choices in operator_choices(dsl, options.get_mut("space")) {
                dag_ml_core::for_each_named_operator(choices, &mut collect)?;
            }
        }
        dag_ml_core::for_each_named_operator(dsl, &mut collect)
    };
    if let Some(pipeline) = input.get_mut("pipeline") {
        match pipeline {
            Value::Array(items) if crate::runs::is_recipe_list(items) => {
                items.iter_mut().try_for_each(&mut visit)?
            }
            _ => visit(pipeline)?,
        }
    }
    if let Some(pipeline) = input.pointer_mut("/options/pipeline") {
        visit(pipeline)?;
    }
    if let Some(step) = input.get_mut("new_model") {
        visit(step)?;
    }
    Ok(names.into_iter().collect())
}

/// The metrics that a recipe names where it ranks models.
fn metrics(value: &Value, place: &str, names: &mut std::collections::BTreeSet<String>) {
    match value {
        Value::Array(items) => items.iter().for_each(|item| metrics(item, place, names)),
        Value::Object(fields) => {
            for (key, value) in fields {
                let ranks = ["selection", "tuning", "refit", "finetune_params"].contains(&place);
                if key == "metric" && ranks {
                    let name = value.get("class").unwrap_or(value).as_str();
                    let name = name.and_then(|name| name.strip_prefix("javascript:"));
                    names.extend(name.map(str::to_owned));
                } else {
                    metrics(value, key, names);
                }
            }
        }
        _ => {}
    }
}

/// Call `act` with the function of the page that reaches Methods and, with `javascript`, the
/// operators of the page.
pub(crate) fn attempt<T, E: std::fmt::Display>(
    host: Option<Function>,
    javascript: bool,
    act: impl FnOnce() -> Result<T, E>,
) -> Result<T, JsError> {
    let act = || match javascript {
        true => crate::bridge::host::with_hosts(vec![Arc::new(crate::bridge::JavaScript)], act),
        false => act(),
    };
    match host {
        Some(host) => crate::bridge::with_host(host, act),
        None => act().map_err(|error| JsError::new(&error.to_string())),
    }
}

/// `[answer, archive]`: the JSON answer of `command`, and the `.n4a` file that it makes. A
/// command that needs Methods has its `host`. `source` is the source of the samples, or the format
/// of a chart.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn browser_command(
    command: &str,
    request: &str,
    source: &str,
    run: &str,
    archive: Option<Vec<u8>>,
    host: Option<Function>,
    javascript: bool,
) -> Result<Array, JsError> {
    let act = || execute(command, request, source, run, archive);
    let (answer, made) = attempt(host, javascript, act)?;
    Ok(Array::of2(&answer.into(), &made))
}

type Made = (String, JsValue);

/// Call `run`, whose finished tasks and trials go to the host.
pub(crate) fn followed<T>(run: impl FnOnce() -> Result<T, RunError>) -> Result<T, RunError> {
    let stopped = Arc::new(AtomicBool::new(false));
    let tell = |stopped: &AtomicBool, name, told: serde_json::Result<String>| {
        let told = told.map_err(text);
        let answer = told.and_then(|told| crate::bridge::call(name, &[told.into()]));
        if answer.map_or(true, |answer| answer == JsValue::FALSE) {
            stopped.store(true, Ordering::SeqCst);
        }
    };
    let (of_task, of_trial) = (Arc::clone(&stopped), Arc::clone(&stopped));
    let watcher = RunWatcher {
        on_task: Arc::new(move |task| {
            tell(&of_task, "nirs4all-task", serde_json::to_string(task));
        }),
        on_trial: Arc::new(move |trials| {
            tell(&of_trial, "nirs4all-trials", serde_json::to_string(trials));
        }),
        stop: Arc::new(move || stopped.load(Ordering::SeqCst)),
    };
    watch(watcher, run)
}

fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

fn execute(
    command: &str,
    request: &str,
    source: &str,
    run: &str,
    archive: Option<Vec<u8>>,
) -> Result<Made, String> {
    let budget = N4aMemoryBudget::host_allocator();
    let library = Path::new("wasm");
    let open = |bytes: Vec<u8>| open_owned_n4a_bytes(bytes.into_boxed_slice(), budget);
    if command == "model-file" {
        let file = open(archive.ok_or("model-file reads the bytes of a file")?)
            .map_err(|error| text(error.for_file("This file")))?;
        let kind = ModelFile::kind(file.manifest(), "This file").map_err(text)?;
        return Ok((json!({"kind": kind}).to_string(), JsValue::UNDEFINED));
    }
    if command == "generate" {
        return Ok((
            format!(
                r#"{{"variants":{}}}"#,
                crate::generation::generate_variants_json(request)?
            ),
            JsValue::UNDEFINED,
        ));
    }
    if command == "compare_preprocessings" {
        let comparison =
            charts::compare_preprocessings(&serde_json::from_str(request).map_err(text)?)?;
        return Ok((
            serde_json::to_string(&comparison).map_err(text)?,
            JsValue::UNDEFINED,
        ));
    }
    if command == "chart" {
        let format = if source.is_empty() {
            "description"
        } else {
            source
        };
        let chart = charts::chart_json(request, format)?;
        return Ok((String::from_utf8(chart).map_err(text)?, JsValue::UNDEFINED));
    }
    if command == "dataset-signal" {
        let matrix = archive.ok_or("dataset-signal needs a matrix")?;
        let info = serde_json::from_str(request).map_err(text)?;
        return Ok((
            dataset_read::dataset_signal(&info, &matrix)?.to_string(),
            JsValue::UNDEFINED,
        ));
    }
    let archive = archive.map(open).transpose().map_err(text)?;
    let input: Value = match request {
        "" => json!({}),
        _ => serde_json::from_str(request).map_err(text)?,
    };
    let answer = match command {
        "numerical-procedure-run" => {
            let request = serde_json::from_value(input).map_err(text)?;
            procedure_charts::run_numerical_procedure(&request).map_err(text)?
        }

        "dataset" => {
            let (mut answer, warnings) = dataset_read::read_dataset(input)?;
            answer["summary"] = dataset_read::summary(&answer["dataset"]);
            answer["warnings"] = json!(warnings);
            answer
        }
        "procedure-charts-run" => procedure_page::run(request).map_err(text)?,
        "inspect_n4a" => {
            n4a_container_view(&archive.ok_or("inspect_n4a reads the bytes of a file")?)
        }
        "training_columns" => training_columns(&input)?,
        "prediction-names" => nirs4all_io_core::dataset_rows::prediction_names(&input)?,
        "explanation-summary" => crate::pipeline_workflow::explanation_summary(&input)?,
        "pipeline_columns" => pipeline_columns(&input, source, library)?,
        // The predictor is a function of the page, which answers the points of these rows. The model
        // of a file or of a run is a `ModelHandle`.
        "calibrate" => pipeline_uncertainty::calibrate(request, None, None, library, run, budget)?,
        "robustness" => pipeline_robustness::robustness(request, None, library, run, budget)?,
        "calibrate_predictions" | "apply_calibration" => {
            let mut asked = ConformalRequest::read(command, request)?;
            match archive {
                Some(archive) => match (asked.options.take(), asked.calibration.take()) {
                    (Some(options), None) => {
                        let file = Path::new("model.n4a");
                        json!(conformal::write_calibrated(
                            &archive,
                            &asked.rows,
                            &options,
                            file,
                            budget
                        )?)
                    }
                    (None, None) => asked.apply(PredictionCalibration::of_file(&archive)?)?,
                    _ => {
                        return Err(
                            "with the bytes of a file, give rows with options, or rows alone"
                                .into(),
                        )
                    }
                },
                None => asked.answer()?,
            }
        }
        "robustness_rows" => json!({"rows": robustness_page::rows(&input)?}),
        "change_spectra" => pipeline_robustness::change_spectra(request, library)?,
        "robustness_report" => pipeline_robustness::robustness_report(request, library)?,
        _ => dataset_read::view_command(command).ok_or_else(|| refusal(command))?(input)?,
    };
    Ok((answer.to_string(), conformal::written()))
}

/// Why a command does not run on a page.
fn refusal(command: &str) -> String {
    format!("a page does not run {command}: use the program of Core")
}

/// The display fields of a portable definition. The Methods module of the page resolves role names.
#[wasm_bindgen]
pub fn pipeline_document(text: &str, resolve: &Function) -> Result<String, JsError> {
    let (_, view) = crate::pipeline_definition::read(text, |name| {
        resolve
            .call1(
                &JsValue::NULL,
                &crate::pipeline_definition::n4m_role_method_id(name)
                    .unwrap()
                    .into(),
            )
            .map(|_| ())
            .map_err(|e| format!("unknown n4m role token {name}: {e:?}"))
    })
    .map_err(|e| JsError::new(&e))?;
    Ok(view.to_string())
}

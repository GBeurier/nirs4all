//! The commands of the Core program that a page runs: the same functions, with the bytes of a
//! `.n4a` file in place of its path.
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use js_sys::{Array, Function, Uint8Array};
use serde_json::{json, Value};
use wasm_bindgen::prelude::*;

use crate::bridge::n4a_owner_native::{
    predict_request, recipe_archive, recipe_record, retrain_request, transform_rows, ModelFile,
};
use crate::conformal_rows::{
    calibrate_container, ConformalOptions, ConformalRequest, ConformalRows, PredictionCalibration,
};
use crate::n4a::{
    open_owned_n4a_bytes, write_n4a_update, N4aMemberInput, N4aMemoryBudget, OwnedN4a,
};
use crate::n4a_owner_portable::n4a_container_view;
use crate::pipeline_workflow::dsl_cut_target::scoring_targets;
use crate::pipeline_workflow::dsl_pipeline::operator_choices;
use crate::pipeline_workflow::dsl_sources::training_columns;
use crate::pipeline_workflow::{
    explain, pipeline_columns, retrain, run as run_recipe, trained_on, transform, validate_pipeline,
};
use crate::runs::{watch, RunError, RunWatcher};
use crate::{charts, conformal, robustness_page};
use crate::{dataset_read, procedure_charts, procedure_page, read_run};
use crate::{pipeline_robustness, pipeline_uncertainty, portable_execution};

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

/// Modules to load before a synchronous call. Let DAG-ML identify the operators
/// so a parameter, a column name or a cell can never import a module.
#[wasm_bindgen]
pub fn javascript_operators(request: &str) -> Result<Vec<String>, JsError> {
    let mut input: Value = serde_json::from_str(request)?;
    let mut names = std::collections::BTreeSet::new();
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
    if let Some(model) = input.get_mut("model") {
        read_run::select_run(model).map_err(|error| JsError::new(&error))?;
        if let Some(pipeline) = model.pointer_mut("/config/pipeline") {
            visit(pipeline)?;
        }
    }
    Ok(names.into_iter().collect())
}

/// `[answer, archive]`: the JSON answer of `command`, and the `.n4a` file that it makes. A
/// command that needs Methods has its `host`. `source` is the source of the samples, or the format
/// of a chart. With `follow`, the host also receives each finished
/// task and trial of a run. Its error stops the run, and so does `false` after a trial.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn browser_command(
    command: &str,
    request: &str,
    source: &str,
    run: &str,
    archive: Option<Vec<u8>>,
    host: Option<Function>,
    follow: bool,
    javascript: bool,
) -> Result<Array, JsError> {
    let act = || execute(command, request, source, run, archive, follow);
    let act = || {
        if javascript {
            crate::bridge::host::with_hosts(vec![Arc::new(crate::bridge::JavaScript)], act)
        } else {
            act()
        }
    };
    let (answer, made) = match host {
        Some(host) => crate::bridge::with_host(host, act)?,
        None => act().map_err(|error| JsError::new(&error))?,
    };
    let made = made.map_or(JsValue::UNDEFINED, |bytes| {
        Uint8Array::from(bytes.as_ref()).into()
    });
    Ok(Array::of2(&answer.into(), &made))
}

type Made = (String, Option<Box<[u8]>>);

/// Call `run`, whose finished tasks and trials go to the host.
fn followed(run: impl FnOnce() -> Result<Value, RunError>) -> Result<Value, RunError> {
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
    follow: bool,
) -> Result<Made, String> {
    let budget = N4aMemoryBudget::host_allocator();
    let library = Path::new("wasm");
    let open = |bytes: Vec<u8>| open_owned_n4a_bytes(bytes.into_boxed_slice(), budget);
    if command == "model-file" {
        let file = open(archive.ok_or("model-file reads the bytes of a file")?)
            .map_err(|error| text(error.for_file("This file")))?;
        let kind = ModelFile::kind(file.manifest(), "This file").map_err(text)?;
        return Ok((json!({"kind": kind}).to_string(), None));
    }
    if command == "generate" {
        return Ok((
            format!(
                r#"{{"variants":{}}}"#,
                crate::generation::generate_variants_json(request)?
            ),
            None,
        ));
    }
    if command == "compare_preprocessings" {
        let comparison =
            charts::compare_preprocessings(&serde_json::from_str(request).map_err(text)?)?;
        return Ok((serde_json::to_string(&comparison).map_err(text)?, None));
    }
    if command == "chart" {
        let format = if source.is_empty() {
            "description"
        } else {
            source
        };
        let chart = charts::chart_json(request, format)?;
        return Ok((String::from_utf8(chart).map_err(text)?, None));
    }
    if command == "dataset-signal" {
        let matrix = archive.ok_or("dataset-signal needs a matrix")?;
        let info = serde_json::from_str(request).map_err(text)?;
        return Ok((
            dataset_read::dataset_signal(&info, &matrix)?.to_string(),
            None,
        ));
    }
    let archive = archive.map(open).transpose().map_err(text)?;
    let mut input: Value = match request {
        "" => json!({}),
        _ => serde_json::from_str(request).map_err(text)?,
    };
    if command == "export" {
        read_run::select_run(&mut input)?;
    } else if matches!(
        command,
        "transform" | "retrain" | "explain" | "trained_on" | "training_columns"
    ) {
        if let Some(model) = input.get_mut("model") {
            read_run::select_run(model)?;
        }
    }
    if command == "retrain" && crate::n4a_owner_native::retrains_run(archive.is_some(), &input) {
        return Ok((retrain(input, library, run)?.to_string(), None));
    }
    crate::n4a_owner_native::model_fields(command, &input)?;
    let answer = match command {
        "diagnostics" => crate::diagnostics::diagnostics(&input)?,
        "run" if follow => followed(|| run_recipe(&input, source, library, run))?,
        "run" => run_recipe(&input, source, library, run)?,
        "model" => {
            let row = input.get("row").filter(|row| !row.is_null());
            read_run::final_model(&input["model"], row)?
        }
        "load_model" => match archive {
            Some(archive) => ModelFile::load(&archive, "This file").map_err(text)?,
            None => {
                validate_pipeline(&input).map_err(text)?;
                input
            }
        },
        "export" => {
            let made = recipe_archive(&input, budget).map_err(text)?;
            return Ok(("{}".into(), Some(made.into_archive_bytes())));
        }
        "explain" => {
            if let Some(archive) = archive {
                let model = recipe_record(&archive).map_err(text)?;
                let fields = input.as_object_mut();
                fields
                    .ok_or("the request is an object")?
                    .insert("model".into(), model);
            }
            explain(&input, library, run)?
        }
        "portable-pipeline-plan" | "portable-pipeline-run" => {
            portable_execution::check_json_keys(request)?;
            match command {
                "portable-pipeline-plan" => portable_execution::plan(&input)?,
                _ => portable_execution::run(&input, library)?,
            }
        }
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
        "trained_on" => json!({"trained_on": trained_on(&input)?}),
        "results" => json!({"rows": read_run::results(input)?}),
        "training_columns" => training_columns(&input)?,
        "prediction-names" => nirs4all_io_core::dataset_rows::prediction_names(&input)?,
        "explanation-summary" => crate::pipeline_workflow::explanation_summary(&input)?,
        "scoring_targets" => scoring_targets(&input)?,
        "pipeline_columns" => pipeline_columns(&input, source, library)?,
        "predict" => predict_request(archive.as_ref(), input, library, run)?,
        "transform" => match archive {
            Some(archive) => transform_rows(&archive, input, library, run).map_err(text)?,
            None => transform(&input, library, run)?,
        },
        "retrain" => {
            let made = retrain_request(archive.as_ref(), &input, library, run).map_err(text)?;
            let answer = json!({"warnings": made.warnings}).to_string();
            return Ok((answer, Some(made.container.into_archive_bytes())));
        }
        "calibrate" | "robustness" => {
            if let Some(archive) = archive {
                if command == "calibrate" && !input["options"].is_null() {
                    let asked: pipeline_uncertainty::ModelCalibration =
                        serde_json::from_value(input).map_err(text)?;
                    if asked.model.is_some() || asked.calibration.is_some() {
                        return Err("with the bytes of a file, give a dataset with options, or a dataset alone".into());
                    }
                    let model = recipe_record(&archive).map_err(text)?;
                    let mut pipeline = pipeline_uncertainty::Model::run(model, library, run)?;
                    let (rows, options) = asked.calibrate(&mut pipeline, run)?;
                    return calibrated(&archive, &rows, options, budget);
                }
                with_model(command, &mut input, &archive)?;
            }
            let request = input.to_string();
            match command {
                "calibrate" => {
                    let audit = pipeline_uncertainty::calibrate;
                    audit(&request, None, None, library, run, budget)?
                }
                _ => pipeline_robustness::robustness(&request, None, library, run, budget)?,
            }
        }
        "calibrate_predictions" | "apply_calibration" => {
            let mut asked = ConformalRequest::read(command, request)?;
            match archive {
                Some(archive) => match (asked.options.take(), asked.calibration.take()) {
                    (Some(options), None) => {
                        return calibrated(&archive, &asked.rows, options, budget)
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
    Ok((answer.to_string(), None))
}

/// The calibration of the model of a file, and a copy of the file that holds both.
fn calibrated(
    archive: &OwnedN4a,
    rows: &ConformalRows,
    options: ConformalOptions,
    budget: N4aMemoryBudget,
) -> Result<Made, String> {
    let (calibration, manifest, bytes) = calibrate_container(archive, rows, options, budget)?;
    let member = N4aMemberInput {
        path: conformal::CALIBRATION_MEMBER,
        bytes: &bytes,
    };
    let (_, made) = write_n4a_update(archive, manifest, vec![member], budget).map_err(text)?;
    Ok((json!(calibration).to_string(), Some(made.into())))
}

/// The model of a file in the request, with the calibration that the file holds for this command.
fn with_model(command: &str, input: &mut Value, archive: &OwnedN4a) -> Result<(), String> {
    let fields = input.as_object_mut().ok_or("the request is an object")?;
    let absent = |name: &str| fields.get(name).is_none_or(Value::is_null);
    let stored = archive.member(conformal::CALIBRATION_MEMBER).is_some();
    let frozen = absent("mode") || fields["mode"] == "clean_frozen";
    let reads = match command {
        "calibrate" => absent("options") && absent("calibration"),
        _ => stored && frozen && absent("calibration") && absent("calibrated"),
    };
    let model = recipe_record(archive).map_err(text)?;
    if reads {
        let name = match command {
            "calibrate" => "calibration",
            _ => "calibrated",
        };
        let read = PredictionCalibration::of_file(archive)?;
        fields.insert(name.into(), json!(read));
    }
    fields.insert("model".into(), model);
    Ok(())
}

/// Why a command does not run on a page.
fn refusal(command: &str) -> String {
    match command {
        "save_experiment" => {
            "a page has no folder for save_experiment: export the model to a .n4a file".into()
        }
        _ => format!("a page does not run {command}: use the program of Core"),
    }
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

#[wasm_bindgen]
pub fn portable_class_names(input: &str) -> Result<Vec<String>, JsError> {
    Ok(crate::pipeline_definition::portable_class_names(
        &serde_json::from_str(input)?,
    ))
}

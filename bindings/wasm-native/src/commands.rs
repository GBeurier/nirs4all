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
use crate::pipeline_workflow::dsl_sources::training_columns;
use crate::pipeline_workflow::{
    explain_pipeline, pipeline_columns, predict_pipeline, retrain_pipeline, run_pipeline,
    trained_on, transform_pipeline, validate_pipeline,
};
use crate::runs::{watch, RunError, RunWatcher};
use crate::{charts, conformal, conformal_rows, results_read, robustness_page};
use crate::{dataset_read, procedure_charts, procedure_page, read_run};
use crate::{pipeline_robustness, pipeline_uncertainty, portable_execution};

/// `[answer, archive]`: the JSON answer of `command`, and the `.n4a` file that it makes. A
/// command that needs Methods has its `host`. `source` is the source of the samples, or the format
/// of a chart. With `follow`, the host also receives each finished
/// task and trial of a run. Its error stops the run, and so does `false` after a trial.
#[wasm_bindgen]
pub fn browser_command(
    command: &str,
    request: &str,
    source: &str,
    run: &str,
    archive: Option<Vec<u8>>,
    host: Option<Function>,
    follow: bool,
) -> Result<Array, JsError> {
    let act = || execute(command, request, source, run, archive, follow);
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
    crate::n4a_owner_native::model_fields(command, &input)?;
    let answer = match command {
        "diagnostics" => crate::diagnostics::diagnostics(&input)?,
        "pipeline-run" if follow => followed(|| run_pipeline(&input, source, library, run))?,
        "pipeline-run" => run_pipeline(&input, source, library, run)?,
        "pipeline-model" => {
            let row = input.get("row").filter(|row| !row.is_null());
            read_run::final_model(&input["model"], row)?
        }
        "pipeline-load" => match archive {
            Some(archive) => recipe_record(&archive).map_err(text)?,
            None => {
                validate_pipeline(&input).map_err(text)?;
                input
            }
        },
        "pipeline-export" => {
            let made = recipe_archive(&input, budget).map_err(text)?;
            return Ok(("{}".into(), Some(made.into_archive_bytes())));
        }
        "pipeline-explain" => {
            if let Some(archive) = archive {
                let model = recipe_record(&archive).map_err(text)?;
                let fields = input.as_object_mut();
                fields
                    .ok_or("the request is an object")?
                    .insert("model".into(), model);
            }
            explain_pipeline(&input, library, run)?
        }
        "pipeline-predict" => predict_pipeline(&input, library, run)?,
        "pipeline-retrain" => retrain_pipeline(input, library, run)?,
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
        "dataset-view" => nirs4all_io_core::dataset_view::dataset_view(input)?,
        "dataset-read" => {
            let (mut answer, warnings) = dataset_read::read_dataset(input)?;
            answer["summary"] = dataset_read::summary(&answer["dataset"]);
            answer["warnings"] = json!(warnings);
            answer
        }
        "procedure-charts-run" => procedure_page::run(request).map_err(text)?,
        "n4a-inspect" => {
            n4a_container_view(&archive.ok_or("n4a-inspect reads the bytes of a file")?)
        }
        "pipeline-trained-on" => json!({"trained_on": trained_on(&input)?}),
        "results-read" => json!({"rows": match input.get("model") {
            Some(run) => read_run::read_run(run, &input["request"])?,
            None => results_read::read_results(&input["results"], &input["request"])?,
        }}),
        "training-columns" => training_columns(&input)?,
        "prediction-names" => nirs4all_io_core::dataset_rows::prediction_names(&input)?,
        "explanation-summary" => crate::pipeline_workflow::explanation_summary(&input)?,
        "scoring-targets" => scoring_targets(&input)?,
        "pipeline-columns" => pipeline_columns(&input, source, library)?,
        "model-predict" => predict_request(archive.as_ref(), input, library, run)?,
        "pipeline-transform" => match archive {
            Some(archive) => transform_rows(&archive, input, library, run).map_err(text)?,
            None => transform_pipeline(&input, library, run)?,
        },
        "model-retrain" => {
            let made = retrain_request(archive.as_ref(), &input, library, run).map_err(text)?;
            let answer = json!({"warnings": made.warnings}).to_string();
            return Ok((answer, Some(made.container.into_archive_bytes())));
        }
        "conformal-pipeline" | "robustness-pipeline" => {
            if let Some(archive) = archive {
                if command == "conformal-pipeline" && !input["options"].is_null() {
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
                "conformal-pipeline" => {
                    let audit = pipeline_uncertainty::conformal_pipeline;
                    audit(&request, None, None, library, run, budget)?
                }
                _ => {
                    pipeline_robustness::robustness_pipeline(&request, None, library, run, budget)?
                }
            }
        }
        "conformal-predictions" => match archive {
            Some(archive) => {
                let mut asked: ConformalRequest = serde_json::from_value(input).map_err(text)?;
                match (asked.options.take(), asked.calibration.take()) {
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
                }
            }
            None => conformal_rows::conformal_request(request)?,
        },
        "robustness-report" => json!({"rows": robustness_page::rows(&input)?}),
        "robustness-datasets" => pipeline_robustness::robustness_datasets(request, library)?,
        "robustness-predictions" => pipeline_robustness::robustness_predictions(request, library)?,
        _ => return Err(refusal(command)),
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
        "conformal-pipeline" => absent("options") && absent("calibration"),
        _ => stored && frozen && absent("calibration") && absent("calibrated"),
    };
    let model = recipe_record(archive).map_err(text)?;
    if reads {
        let name = match command {
            "conformal-pipeline" => "calibration",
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
        "pipeline-save" => {
            "a page has no folder for pipeline-save: export the model to a .n4a file".into()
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

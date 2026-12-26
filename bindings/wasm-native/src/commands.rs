//! The commands of the Core program that a page runs: the same functions, with the bytes of a
//! `.n4a` file in place of its path.
use std::path::Path;

use js_sys::{Array, Function, Uint8Array};
use serde_json::{json, Value};
use wasm_bindgen::prelude::*;

use crate::bridge::n4a_owner_native::{
    predict_rows, recipe_archive, recipe_record, retrain_request, transform_rows, ModelFile,
};
use crate::n4a::{open_owned_n4a_bytes, N4aMemoryBudget, OwnedN4a};
use crate::pipeline_workflow::dsl_sources::training_columns;
use crate::pipeline_workflow::{run_pipeline, trained_on, transform_pipeline};
use crate::{conformal, pipeline_robustness, pipeline_uncertainty, read_run};

/// `[answer, archive]`: the JSON answer of `command`, and the `.n4a` file that it makes. A
/// command that needs Methods has its `host`.
#[wasm_bindgen]
pub fn browser_command(
    command: &str,
    request: &str,
    source: &str,
    run: &str,
    archive: Option<Vec<u8>>,
    host: Option<Function>,
) -> Result<Array, JsError> {
    let act = || execute(command, request, source, run, archive);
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
        let file = open(archive.ok_or("model-file reads the bytes of a file")?).ok();
        let kind = file.and_then(|file| ModelFile::of(file.manifest()));
        return Ok((json!({"kind": kind.map(ModelFile::name)}).to_string(), None));
    }
    let archive = archive.map(open).transpose().map_err(text)?;
    let mut input: Value = match request {
        "" => json!({}),
        _ => serde_json::from_str(request).map_err(text)?,
    };
    let answer = match command {
        "pipeline-run" => run_pipeline(&input, source, library, run)?,
        "pipeline-model" => {
            let row = input.get("row").filter(|row| !row.is_null());
            read_run::final_model(&input["model"], row)?
        }
        "pipeline-load" => {
            let archive = archive.ok_or("pipeline-load reads the bytes of a file")?;
            recipe_record(&archive).map_err(text)?
        }
        "pipeline-export" => {
            let made = recipe_archive(&input, budget).map_err(text)?;
            return Ok(("{}".into(), Some(made.into_archive_bytes())));
        }
        "pipeline-trained-on" => json!({"trained_on": trained_on(&input)?}),
        "results-read" => json!({"rows": read_run::read_run(&input["model"], &input["request"])?}),
        "training-columns" => training_columns(&input)?,
        "model-predict" => {
            let archive = archive.ok_or("model-predict reads the bytes of a file")?;
            predict_rows(&archive, &input, library, run).map_err(text)?
        }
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
                with_model(&mut input, &archive)?;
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
        "robustness-datasets" => pipeline_robustness::robustness_datasets(request, library)?,
        "robustness-predictions" => pipeline_robustness::robustness_predictions(request, library)?,
        _ => return Err(refusal(command)),
    };
    Ok((answer.to_string(), None))
}

/// The model of a file in the request.
fn with_model(input: &mut Value, archive: &OwnedN4a) -> Result<(), String> {
    let given = |name: &str| input.get(name).is_some_and(|value| !value.is_null());
    let own = given("calibration") || given("calibrated") || given("options");
    if !own && archive.member(conformal::CALIBRATION_MEMBER).is_some() {
        return Err("a page does not read the calibration of a .n4a file: give the result of calibratePipeline, or use Node.js".into());
    }
    let model = recipe_record(archive).map_err(text)?;
    let fields = input.as_object_mut().ok_or("the request is an object")?;
    fields.insert("model".into(), model);
    Ok(())
}

/// Why a command does not run on a page.
fn refusal(command: &str) -> String {
    match command {
        "pipeline-explain" => "a page does not explain the model of a recipe: Core has no JavaScript carrier for the explainers of Methods. Export the model to a .n4a file and use Node.js, Python, R or Octave".into(),
        "pipeline-save" => "a page has no folder for an experiment: export the model to a .n4a file".into(),
        _ => format!("a page does not run {command}: use the program of Core"),
    }
}

//! Run a recipe into a folder of results, ask that folder questions, and take a model out of it.
//! R and Octave work through these commands.
use super::*;
use crate::ask::{ask, Question, Results};
use crate::conformal_rows::PredictionCalibration;
use crate::given_results::Said;
use crate::native_workspace::{self, Filter, Pins};
use crate::open_model::Retrained;
use crate::open_results::OpenResults;
use crate::run_folder;
use crate::run_output::RunOutput;
use dag_ml_results::store::RunStore;

pub(super) fn options(command: &str) -> Option<&'static [&'static str]> {
    Some(match command {
        "ask" => &["input", "output", "methods-library"],
        "predictions" | "add_predictions" | "with_measured" | "predict_calibrated" => {
            &["input", "output", "destination"]
        }
        "save" => &["input", "output", "destination"],
        "export" => &["input", "output", "destination", "archive", "model"],
        "run" => &[
            "input",
            "output",
            "destination",
            "source-id",
            "methods-library",
            "run-id",
            "progress",
            "trials",
            "stop",
        ],
        "retrain" => &[
            "input",
            "output",
            "destination",
            "archive",
            "model",
            "methods-library",
            "run-id",
        ],
        _ => return None,
    })
}

pub(super) fn execute(command: &str, values: &BTreeMap<String, OsString>) -> Result<()> {
    if command == "run" && !values.contains_key("run-id") {
        return Err("missing --run-id, a name for this run, such as `--run-id first`".into());
    }
    if command == "predictions" || command == "with_measured" {
        return of_table(command, values);
    }
    let text = read_json_transport(Path::new(required(values, "input")?))?;
    let mut input: Value = serde_json::from_str(&text)
        .map_err(|error| format!("--input of `{command}` is a JSON file: {error}"))?;
    match command {
        "ask" => answer(values, input),
        "save" => {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Saved {
                /// Folders of results, which make one when there are several.
                results: Vec<PathBuf>,
            }
            let asked: Saved = serde_json::from_value(input)?;
            put(values, &opened(&asked.results)?)
        }
        "add_predictions" => {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Added {
                results: Vec<PathBuf>,
                /// The folder that `predictions` wrote.
                predictions: PathBuf,
                #[serde(default)]
                said: Said,
            }
            let asked: Added = serde_json::from_value(input)?;
            let given = OpenResults::open(&asked.predictions)?;
            let all = opened(&asked.results)?.add(&given, &asked.said)?;
            let added = all.results().stores.last().expect("the one that was added");
            put(values, &OpenResults::of_predictions(RunStore::clone(added)))
        }
        "predict_calibrated" => {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Calibrated {
                /// The answer of a calibration, or the `.n4a` that holds it.
                calibration: Value,
                predictions: PathBuf,
            }
            let asked: Calibrated = serde_json::from_value(input)?;
            let calibration = PredictionCalibration::open(asked.calibration)?;
            put(
                values,
                &OpenResults::open(&asked.predictions)?.calibrated(&calibration)?,
            )
        }
        "export" => {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Exported {
                #[serde(default)]
                contents: crate::model_contents::Contents,
            }
            let asked: Exported = serde_json::from_value(input)?;
            let target = model_file(Path::new(required(values, "destination")?))?;
            let receipt = super::models::open(values)?.export(&target, &asked.contents)?;
            emit_json(values, &receipt)
        }
        "run" => {
            let library = Path::new(required(values, "methods-library")?);
            let run_id = text_option(values, "run-id")?;
            read_named_dataset(&mut input, false)?;
            let source = match values.contains_key("source-id") {
                true => text_option(values, "source-id")?,
                false => "",
            };
            let run = || crate::pipeline_workflow::run(&input, source, library, run_id);
            let output = match follower(values)? {
                Some(follower) => crate::runs::watch(follower, run)?,
                None => run()?,
            };
            written(values, &output)
        }
        "retrain" => {
            read_named_dataset(&mut input, false)?;
            crate::n4a_owner_native::model_fields("retrain", &input)?;
            let library = Path::new(required(values, "methods-library")?);
            let run_id = text_option(values, "run-id")?;
            match super::models::open(values)?.retrain(input, library, run_id)? {
                Retrained::Run(run) => {
                    say(run
                        .results()
                        .stores
                        .iter()
                        .flat_map(|store| &store.run.warnings));
                    put(values, &run)
                }
                // A transfer, or a model without folds, gives one fit without a score.
                Retrained::Model(model, warnings) => {
                    say(warnings.iter());
                    let path = model_file(Path::new(required(values, "destination")?))?;
                    crate::publication::publish_model(model.file()?.archive_bytes(), &path)?;
                    emit_json(values, &json!({"model": path}))
                }
            }
        }
        _ => unreachable!("only these commands have options here"),
    }
}

/// The commands that read a table of predictions, as a frame.
fn of_table(command: &str, values: &BTreeMap<String, OsString>) -> Result<()> {
    let bytes = std::fs::read(required(values, "input")?)?;
    let mut given = dag_ml_results::frame::read_frame(&bytes)?;
    if command == "predictions" {
        let store = crate::given_results::of_frame(&given)?;
        return put(values, &OpenResults::of_predictions(store));
    }
    let folder = given.record["predictions"].take();
    let folder = folder
        .as_str()
        .ok_or("name the folder of the `predictions`")?;
    put(
        values,
        &OpenResults::open(Path::new(folder))?.with_measured(&given)?,
    )
}

fn opened(folders: &[PathBuf]) -> Result<OpenResults> {
    let parts = folders.iter().map(|path| OpenResults::open(path));
    let parts = parts.collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(OpenResults::join(&parts.iter().collect::<Vec<_>>()))
}

/// Write a folder of results and say where it is.
pub(super) fn put(values: &BTreeMap<String, OsString>, results: &OpenResults) -> Result<()> {
    let folder = Path::new(required(values, "destination")?);
    results.save(folder)?;
    emit_json(values, &json!({"results": folder}))
}

/// Tell each warning once on the error stream.
fn say<'a>(warnings: impl Iterator<Item = &'a String>) {
    for warning in warnings.collect::<std::collections::BTreeSet<_>>() {
        eprintln!("{warning}");
    }
}

/// The answer of a question is a frame, and not JSON.
fn answer(values: &BTreeMap<String, OsString>, input: Value) -> Result<()> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        /// Folders of results, or model files.
        #[serde(default)]
        results: Vec<PathBuf>,
        /// The runs of a workspace that `filter` accepts, all of them when absent.
        #[serde(default)]
        workspace: Option<PathBuf>,
        #[serde(default)]
        filter: Filter,
        /// In place of the runs: the predictions that the workspace keeps under this name.
        #[serde(default)]
        saved_predictions: Option<String>,
        /// The state of the workspace that the reader saw.
        #[serde(default)]
        pins: Pins,
        question: Question,
    }
    let asked: Request = serde_json::from_value(input)?;
    let mut results = opened(&asked.results)?.results().clone();
    if let Some(root) = &asked.workspace {
        let own = match &asked.saved_predictions {
            Some(name) => native_workspace::load_predictions(root, &asked.pins, name)?,
            None => native_workspace::results(root, &asked.pins, &asked.filter)?,
        };
        results = match asked.results.is_empty() {
            true => own,
            // The choice of a call says nothing of results that are put together later.
            false => Results {
                stores: [results.stores, own.stores].concat(),
                call: None,
            },
        };
    }
    // The quantiles of a summary come from Methods.
    let library = values.get("methods-library").map(Path::new);
    let _runtime = library
        .map(crate::methods::configure_methods_runtime_for_source)
        .transpose()?;
    let answer = ask(&results, &asked.question)?;
    emit_bytes(values, &crate::ask::frame(&answer))
}

/// Write the folder of a run and say where it is. The error stream has the warnings.
fn written(values: &BTreeMap<String, OsString>, output: &RunOutput) -> Result<()> {
    let call = output.record["warnings"].as_array().into_iter().flatten();
    let call = call.filter_map(|one| one.as_str().map(str::to_owned));
    let call = call.collect::<Vec<_>>();
    let runs = output.stores.iter().flat_map(|store| &store.run.warnings);
    say(call.iter().chain(runs));
    if output.stores.is_empty() {
        // A recipe without a model gives the rows after its steps.
        return emit_json(values, &output.record);
    }
    let folder = Path::new(required(values, "destination")?);
    run_folder::save(output, folder)?;
    emit_json(values, &json!({"results": folder}))
}

#[cfg(test)]
#[path = "results_tests.rs"]
mod tests;

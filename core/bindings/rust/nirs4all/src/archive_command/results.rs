//! Run a recipe into a folder of results, ask that folder questions, and take a model out of it.
//! R and Octave work through these commands.
use super::*;
use crate::ask::{ask, Question, Results};
use crate::conformal_rows::PredictionCalibration;
use crate::given_results::Said;
use crate::native_workspace::{self, Filter, Pins};
use crate::open_model::{model_path, Retrained};
use crate::open_results::OpenResults;
use crate::run_folder;
use crate::run_output::RunOutput;
use dag_ml_results::store::RunStore;

pub(super) fn options(command: &str) -> Option<&'static [&'static str]> {
    Some(match command {
        "ask" => &["input", "output", "methods-library"],
        "conformal_metrics" => &["input", "output"],
        "predictions" | "add_predictions" | "with_measured" | "predict_calibrated" => {
            &["input", "output", "destination"]
        }
        "save" => &["input", "output", "destination"],
        "export" => &["input", "output", "destination", "archive", "model"],
        "run" => &[
            "input",
            "data",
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
            "data",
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

/// Where the predictions of a program are.
#[derive(Deserialize)]
#[serde(untagged)]
enum Predictions {
    /// The folder that `predictions` or `predict` wrote.
    Folder(PathBuf),
    Saved(SavedPredictions),
}

/// The predictions that a workspace keeps under a name.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedPredictions {
    workspace: PathBuf,
    saved_predictions: String,
    /// The state of the workspace that the reader saw.
    #[serde(default)]
    pins: Pins,
}

impl Predictions {
    fn open(&self) -> std::result::Result<OpenResults, String> {
        match self {
            Self::Folder(path) => open_results(path),
            Self::Saved(own) => {
                OpenResults::of_saved_predictions(&own.workspace, &own.pins, &own.saved_predictions)
            }
        }
    }
}

/// The results of a folder or of a file, or all the runs of a workspace.
fn open_results(path: &Path) -> std::result::Result<OpenResults, String> {
    match native_workspace::is_workspace(path) {
        true => OpenResults::of_workspace(path, &Pins::default(), &Value::Null),
        false => OpenResults::open(path),
    }
}

pub(super) fn execute(command: &str, values: &Values) -> Result<()> {
    match command {
        "run" => return run(values),
        "retrain" => return retrain(values),
        "predictions" | "with_measured" => return of_table(command, values),
        _ => {}
    }
    let input = match values.contains_key("input") || command != "export" {
        true => {
            let text = read_json_transport(Path::new(required(values, "input")?))?;
            serde_json::from_str(&text)
                .map_err(|error| format!("--input of `{command}` is a JSON file: {error}"))?
        }
        // The parts that the file has by default.
        false => json!({}),
    };
    match command {
        "ask" => answer(values, input),
        "save" => put(values, &saved(input)?),
        "add_predictions" => {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Added {
                results: Vec<PathBuf>,
                predictions: Predictions,
                #[serde(default)]
                said: Said,
            }
            let asked: Added = serde_json::from_value(input)?;
            let given = asked.predictions.open()?;
            let all = opened(&asked.results)?.add(&given, &asked.said)?;
            let added = all.results().stores.last().expect("the one that was added");
            put(values, &OpenResults::of_predictions(RunStore::clone(added)))
        }
        "predict_calibrated" | "conformal_metrics" => {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Calibrated {
                /// The answer of a calibration, or the `.n4a` that holds it.
                calibration: Value,
                predictions: Predictions,
            }
            let asked: Calibrated = serde_json::from_value(input)?;
            let calibration = PredictionCalibration::open(asked.calibration)?;
            let predictions = asked.predictions.open()?;
            if command == "predict_calibrated" {
                return put(values, &predictions.calibrated(&calibration)?);
            }
            let [store] = &predictions.results().stores[..] else {
                return Err("this needs the predictions of one model".into());
            };
            let metrics = crate::given_results::conformal_metrics(store, &calibration)?;
            emit_json(values, &metrics)
        }
        "export" => {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Exported {
                #[serde(default)]
                contents: crate::model_contents::Contents,
            }
            let asked: Exported = serde_json::from_value(input)?;
            let target = Path::new(required(values, "destination")?);
            let receipt = super::models::open(values)?.export(target, &asked.contents)?;
            emit_json(values, &receipt)
        }
        _ => unreachable!("only these commands have options here"),
    }
}

fn run(values: &Values) -> Result<()> {
    if !values.contains_key("run-id") {
        return Err("missing --run-id, a name for this run, such as `--run-id first`".into());
    }
    let asked = request("run", values)?;
    let library = Path::new(required(values, "methods-library")?);
    let run_id = text_option(values, "run-id")?;
    let source = match values.contains_key("source-id") {
        true => text_option(values, "source-id")?,
        false => "",
    };
    let run = || crate::pipeline_workflow::run(&asked, source, library, run_id);
    let output = match follower(values)? {
        Some(follower) => crate::runs::watch(follower, run)?,
        None => run()?,
    };
    written(values, &output)
}

fn retrain(values: &Values) -> Result<()> {
    let asked = request("retrain", values)?;
    crate::n4a_owner_native::model_fields("retrain", &asked.fields)?;
    let library = Path::new(required(values, "methods-library")?);
    let run_id = text_option(values, "run-id")?;
    match super::models::open(values)?.retrain(asked, library, run_id)? {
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
            let path = model_path(Path::new(required(values, "destination")?))?;
            crate::publication::publish_model(model.file()?.archive_bytes(), &path)?;
            emit_json(values, &json!({"model": path}))
        }
    }
}

/// The results that `save` copies.
fn saved(input: Value) -> Result<OpenResults> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Saved {
        /// Folders of results, which make one when there are several.
        #[serde(default)]
        results: Vec<PathBuf>,
        /// The runs of a workspace that `filter` accepts, all of them when absent.
        #[serde(default)]
        workspace: Option<PathBuf>,
        #[serde(default)]
        filter: Value,
        /// In place of the runs: the predictions that the workspace keeps under this name.
        #[serde(default)]
        saved_predictions: Option<String>,
        /// The state of the workspace that the reader saw.
        #[serde(default)]
        pins: Pins,
    }
    let asked: Saved = serde_json::from_value(input)?;
    let folders = opened(&asked.results)?;
    let Some(root) = &asked.workspace else {
        if asked.results.is_empty() {
            return Err("give the `results` or the `workspace` to save".into());
        }
        return Ok(folders);
    };
    let own = match &asked.saved_predictions {
        Some(name) => OpenResults::of_saved_predictions(root, &asked.pins, name)?,
        None => OpenResults::of_workspace(root, &asked.pins, &asked.filter)?,
    };
    Ok(match asked.results.is_empty() {
        true => own,
        false => OpenResults::join(&[&folders, &own]),
    })
}

/// The commands that read a table of predictions, as a frame.
fn of_table(command: &str, values: &BTreeMap<String, OsString>) -> Result<()> {
    let bytes = std::fs::read(required(values, "input")?)?;
    let mut given = dag_ml_results::frame::read_frame(&bytes)?;
    if command == "predictions" {
        let store = crate::given_results::of_frame(&given)?;
        return put(values, &OpenResults::of_predictions(store));
    }
    let predictions = Predictions::deserialize(given.record["predictions"].take());
    let predictions = predictions.map_err(|_| "name the folder of the `predictions`")?;
    put(values, &predictions.open()?.with_measured(&given)?)
}

fn opened(folders: &[PathBuf]) -> Result<OpenResults> {
    let parts = folders.iter().map(|path| open_results(path));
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
                warnings: results.warnings,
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

/// Write the folder of a run and say where it is, with the charts of the recipes and the rows after
/// the steps of a recipe without a model. The error stream has the warnings.
fn written(values: &BTreeMap<String, OsString>, output: &RunOutput) -> Result<()> {
    let runs = output.stores.iter().flat_map(|store| &store.run.warnings);
    say(output.warnings.iter().chain(runs));
    let folder = Path::new(required(values, "destination")?);
    run_folder::save(output, folder)?;
    let (mut charts, mut rows) = (Vec::new(), Vec::new());
    for (run, store) in output.runs.iter().zip(&output.stores) {
        let id = &store.run.id;
        if !run.charts.is_empty() {
            charts.push(json!({"run": id, "charts": run.charts}));
        }
        if let Some(made) = &run.rows {
            rows.push(json!({"run": id, "rows": made}));
        }
    }
    emit_json(
        values,
        &json!({"results": folder, "charts": charts, "rows": rows}),
    )
}

#[cfg(test)]
#[path = "results_tests.rs"]
mod tests;

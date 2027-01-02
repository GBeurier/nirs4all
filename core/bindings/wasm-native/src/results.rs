//! The results of runs and their fitted models, as objects that a page holds. Questions and answers
//! cross as in every language: a small JSON text, and a frame of tables. A call that computes takes
//! the function of the page that reaches Methods, as `host`. With `javascript`, this function also
//! runs the operators and the metrics of JavaScript.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use dag_ml_core::ESTIMATOR_METHOD_PARAM;
use js_sys::{Array, Function, Uint8Array};
use serde_json::json;
use wasm_bindgen::prelude::*;

use crate::ask::{frame, read_frame};
use crate::charts::chart_output;
use crate::commands::{attempt, followed, javascript_operators};
use crate::conformal_rows::PredictionCalibration;
use crate::datasets::Asked;
use crate::given_results::{conformal_metrics, of_frame};
use crate::model_contents::{receipt, Contents, Given};
use crate::n4a::{open_owned_n4a_bytes, N4aMemoryBudget};
use crate::n4a_owner_portable::read_stored_training;
use crate::open_model::{OpenModel, Retrained};
use crate::open_results::OpenResults;
use crate::run_folder::Folder;

fn refused(detail: impl std::fmt::Display) -> JsError {
    JsError::new(&detail.to_string())
}

fn library() -> &'static Path {
    Path::new("wasm")
}

/// The answer of a calibration in a text, or the one of a `.n4a` file in its bytes.
fn calibration(text: &str, archive: Option<Vec<u8>>) -> Result<PredictionCalibration, JsError> {
    let Some(bytes) = archive else {
        return PredictionCalibration::from_value(serde_json::from_str(text)?).map_err(refused);
    };
    let file = open_owned_n4a_bytes(bytes.into(), N4aMemoryBudget::host_allocator());
    let file = file.map_err(|error| refused(error.for_file("This file")))?;
    PredictionCalibration::of_file(&file).map_err(refused)
}

/// Results to ask, with the fitted models behind them.
#[wasm_bindgen]
pub struct ResultsHandle(OpenResults);

#[wasm_bindgen]
impl ResultsHandle {
    /// The files of a folder of results, by their paths in it.
    pub fn of_folder(names: Vec<String>, bytes: Vec<Uint8Array>) -> Result<Self, JsError> {
        let files = names.into_iter().zip(bytes);
        let files = files.map(|(name, bytes)| (name, bytes.to_vec()));
        let folder = Folder::Files(Arc::new(files.collect::<BTreeMap<_, _>>()));
        OpenResults::of_folder(folder).map(Self).map_err(refused)
    }

    /// A model file with the results that it holds.
    pub fn of_file(bytes: Vec<u8>) -> Result<Self, JsError> {
        let opened = OpenResults::of_file(bytes, "This file");
        opened.map(Self).map_err(refused)
    }

    /// The predictions of another program, as the frame of a table.
    pub fn predictions(given: &[u8]) -> Result<Self, JsError> {
        let store = of_frame(&read_frame(given).map_err(refused)?).map_err(refused)?;
        Ok(Self(OpenResults::of_predictions(store)))
    }

    /// These results and the `other` ones together.
    pub fn join(&self, other: &Self) -> Self {
        Self(OpenResults::join(&[&self.0, &other.0]))
    }

    /// The frame of the answer.
    pub fn ask(
        &self,
        question: &str,
        host: Option<Function>,
        javascript: bool,
    ) -> Result<Vec<u8>, JsError> {
        let question = serde_json::from_str(question).map_err(refused)?;
        let answer = attempt(host, javascript, || self.0.ask(&question))?;
        Ok(frame(&answer))
    }

    /// The fitted model with this id, or the one that `best` predicts with.
    pub fn model(&self, id: Option<String>) -> Result<ModelHandle, JsError> {
        let model = self.0.model(id.as_deref());
        model.map(ModelHandle).map_err(refused)
    }

    /// The rows after the steps of each recipe without a model, as a list in JSON.
    pub fn rows(&self) -> String {
        json!(self.0.rows()).to_string()
    }

    /// The chart of a dataset that also shows these results: a description without a `format`.
    pub fn chart(
        &self,
        asked: Asked,
        format: Option<String>,
        host: Option<Function>,
        javascript: bool,
    ) -> Result<String, JsError> {
        let format = format.as_deref().unwrap_or("description");
        let (_, chart) = attempt(host, javascript, || {
            chart_output(&asked.request()?, Some(self.0.results()), format)
        })?;
        Ok(String::from_utf8(chart)?)
    }

    /// The files of the folder that other languages open: pairs of a path and its bytes.
    pub fn files(&self) -> Result<Array, JsError> {
        let files = self.0.files().map_err(refused)?.into_iter();
        let pairs =
            files.map(|(name, bytes)| Array::of2(&name.into(), &Uint8Array::from(&bytes[..])));
        Ok(pairs.collect())
    }

    /// These results with the predictions of another program beside them. `said` names them, as
    /// JSON.
    pub fn add(&self, given: &Self, said: &str) -> Result<Self, JsError> {
        let said = serde_json::from_str(said).map_err(refused)?;
        self.0.add(&given.0, &said).map(Self).map_err(refused)
    }

    /// These predictions with measured values, from the frame of a table.
    pub fn with_measured(&self, measured: &[u8]) -> Result<Self, JsError> {
        let measured = read_frame(measured).map_err(refused)?;
        self.0.with_measured(&measured).map(Self).map_err(refused)
    }

    /// These predictions with the intervals of a calibration: its answer as JSON, or the bytes of
    /// the `.n4a` file that holds it.
    pub fn calibrated(
        &self,
        text: Option<String>,
        archive: Option<Vec<u8>>,
    ) -> Result<Self, JsError> {
        let calibration = calibration(&text.unwrap_or_default(), archive)?;
        self.0.calibrated(&calibration).map(Self).map_err(refused)
    }

    /// The coverage and the widths of these intervals on the measured values, as JSON.
    pub fn conformal_metrics(
        &self,
        text: Option<String>,
        archive: Option<Vec<u8>>,
    ) -> Result<String, JsError> {
        let calibration = calibration(&text.unwrap_or_default(), archive)?;
        let [store] = &self.0.results().stores[..] else {
            return Err(JsError::new("this needs the predictions of one model"));
        };
        let metrics = conformal_metrics(store, &calibration).map_err(refused)?;
        Ok(metrics.to_string())
    }
}

/// A fitted model.
#[wasm_bindgen]
pub struct ModelHandle(OpenModel);

#[wasm_bindgen]
impl ModelHandle {
    /// The kind of the model, its name, its configuration and its classes, as JSON.
    pub fn facts(&self) -> String {
        self.0.facts().to_string()
    }

    /// The operators of JavaScript in the recipe of this model. The page loads them before a call
    /// that runs them.
    pub fn operators(&self) -> Result<Vec<String>, JsError> {
        let mut facts = self.0.facts();
        if facts["kind"] == "run" {
            return javascript_operators(
                &json!({"pipeline": facts["config"]["pipeline"].take()}).to_string(),
            );
        }
        // The file of one fit has the operators of its steps, without a recipe.
        let file = self.0.file().map_err(refused)?;
        let stored = read_stored_training(&*file, file.memory_budget()).map_err(refused)?;
        let nodes = stored.fit.plan().graph_plan.graph.nodes.iter();
        let names = nodes.filter_map(|node| node.params.get(ESTIMATOR_METHOD_PARAM)?.as_str());
        let names = names.filter_map(|name| name.strip_prefix("javascript:"));
        Ok(names.map(str::to_owned).collect())
    }

    /// The predictions of the rows of a request as results: with their scores when the rows have
    /// measured values.
    pub fn predictions(
        &self,
        asked: Asked,
        run_id: &str,
        host: Option<Function>,
        javascript: bool,
    ) -> Result<ResultsHandle, JsError> {
        let ask = || (self.0).predictions(asked.request()?, library(), run_id);
        attempt(host, javascript, ask).map(ResultsHandle)
    }

    /// The rows after the fitted steps, as JSON. `step` in the request names one.
    pub fn transform(
        &self,
        asked: Asked,
        run_id: &str,
        host: Option<Function>,
        javascript: bool,
    ) -> Result<String, JsError> {
        let ask = || (self.0).transform(asked.request()?, library(), run_id);
        Ok(attempt(host, javascript, ask)?.to_string())
    }

    pub fn explain(
        &self,
        asked: Asked,
        run_id: &str,
        host: Option<Function>,
        javascript: bool,
    ) -> Result<String, JsError> {
        let ask = || (self.0).explain(asked.request()?, library(), run_id);
        Ok(attempt(host, javascript, ask)?.to_string())
    }

    /// `[calibration, file]`: the calibration of this model as JSON and, with `file`, the bytes of
    /// its `.n4a` file with the calibration.
    pub fn calibrate(
        &self,
        asked: Asked,
        file: bool,
        run_id: &str,
        host: Option<Function>,
        javascript: bool,
    ) -> Result<Array, JsError> {
        let destination = file.then(|| Path::new("model.n4a"));
        let ask = || (self.0).calibrate(asked.request()?, destination, library(), run_id);
        let answer = attempt(host, javascript, ask)?.to_string();
        Ok(Array::of2(&answer.into(), &crate::conformal::written()))
    }

    /// How the predictions of this model change with its spectra, as JSON.
    pub fn robustness(
        &self,
        asked: Asked,
        run_id: &str,
        host: Option<Function>,
        javascript: bool,
    ) -> Result<String, JsError> {
        let ask = || (self.0).robustness(asked.request()?, library(), run_id);
        Ok(attempt(host, javascript, ask)?.to_string())
    }

    /// Whether the run of this model trained on the `dataset` of a request, as JSON.
    pub fn trained_on(&self, asked: Asked) -> Result<String, JsError> {
        let request = asked.request().map_err(refused)?;
        let dataset = request.dataset("dataset").map_err(refused)?;
        let trained = self.0.trained_on(dataset).map_err(refused)?;
        Ok(json!({"trained_on": trained}).to_string())
    }

    /// The columns of the sources `given` that hold the bands of the training, as JSON.
    pub fn training_columns(&self, asked: Asked) -> Result<String, JsError> {
        let request = asked.request().map_err(refused)?;
        let found = self.0.training_columns(&request).map_err(refused)?;
        Ok(found.to_string())
    }

    /// `[results, model, warnings]`: a full training gives results, and a transfer one model.
    pub fn retrain(
        &self,
        asked: Asked,
        run_id: &str,
        host: Option<Function>,
        javascript: bool,
    ) -> Result<Array, JsError> {
        let made = attempt(host, javascript, || {
            self.0.retrain(asked.request()?, library(), run_id)
        })?;
        Ok(match made {
            Retrained::Run(results) => {
                let warnings = texts(warnings_of(&results));
                Array::of3(
                    &ResultsHandle(results).into(),
                    &JsValue::UNDEFINED,
                    &warnings,
                )
            }
            Retrained::Model(model, warnings) => {
                Array::of3(&JsValue::UNDEFINED, &Self(model).into(), &texts(warnings))
            }
        })
    }

    /// `[bytes, receipt]`: the `.n4a` file of the model, and what it holds as JSON. `contents` is a
    /// preset, a list or an object as JSON. The files of the user that it names come beside it, each
    /// one with its part, its name and its bytes.
    pub fn export(
        &self,
        contents: &str,
        parts: Vec<String>,
        names: Vec<String>,
        bytes: Vec<Uint8Array>,
    ) -> Result<Array, JsError> {
        let contents = serde_json::from_str::<Contents>(contents)?;
        let files = parts.into_iter().zip(names).zip(bytes);
        let files = files.map(|((part, name), bytes)| Given {
            part,
            name,
            bytes: bytes.to_vec(),
        });
        let made = self
            .0
            .archive(&contents, files.collect())
            .map_err(refused)?;
        let receipt = receipt(&made).map_err(refused)?.to_string();
        Ok(Array::of2(
            &Uint8Array::from(made.archive_bytes()),
            &receipt.into(),
        ))
    }

    /// The fitted model without the other steps, as its host stored it. `fold` names the one of a
    /// fold.
    pub fn fitted_model(&self, fold: Option<String>) -> Result<Vec<u8>, JsError> {
        Ok(self
            .0
            .fitted_model(fold.as_deref())
            .map_err(refused)?
            .to_vec())
    }
}

/// `[results, warnings]` of a recipe, or of several, on one dataset or several. With `follow`, the
/// host also receives each finished task and trial. Its error stops the run, and so does `false`
/// after a trial.
#[wasm_bindgen]
pub fn run_pipeline(
    asked: Asked,
    source: &str,
    run_id: &str,
    host: Function,
    follow: bool,
    javascript: bool,
) -> Result<Array, JsError> {
    let request = asked.request().map_err(refused)?;
    let run = || crate::pipeline_workflow::run(&request, source, library(), run_id);
    let mut output = attempt(Some(host), javascript, || match follow {
        true => followed(run),
        false => run(),
    })?;
    for run in &mut output.runs {
        // They are for a caller that draws them.
        run.charts.clear();
    }
    let results = OpenResults::of_run(output);
    let warnings = texts(warnings_of(&results));
    Ok(Array::of2(&ResultsHandle(results).into(), &warnings))
}

/// The warnings of a call and those of its runs, each one once.
fn warnings_of(results: &OpenResults) -> Vec<String> {
    let results = results.results();
    let runs = results.stores.iter();
    let every = runs.flat_map(|store| &store.run.warnings);
    let every = every.chain(&results.warnings);
    let every = every.cloned().collect::<BTreeSet<_>>();
    every.into_iter().collect()
}

fn texts(all: Vec<String>) -> JsValue {
    all.into_iter().map(JsValue::from).collect::<Array>().into()
}

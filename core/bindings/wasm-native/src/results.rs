//! The results of runs and their fitted models, as objects that a page holds. Questions and answers
//! cross as in every language: a small JSON text, and a frame of tables. A call that computes takes
//! the function of the page that reaches Methods, as `host`. With `javascript`, this function also
//! runs the operators and the metrics of JavaScript.
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use dag_ml_core::{NumericMatrix, ESTIMATOR_METHOD_PARAM};
use js_sys::{Array, Function, Uint8Array};
use serde_json::{json, Value};
use wasm_bindgen::prelude::*;

use crate::ask::{frame, read_frame};
use crate::commands::{attempt, followed, javascript_operators};
use crate::conformal_rows::PredictionCalibration;
use crate::given_results::of_frame;
use crate::model_contents::{receipt, Contents, Given};
use crate::n4a::{open_owned_n4a_bytes, N4aMemoryBudget};
use crate::n4a_owner_portable::read_stored_training;
use crate::open_model::{OpenModel, Retrained};
use crate::open_results::OpenResults;
use crate::run_folder::Folder;
use crate::run_states::beside;
use crate::runs::RunError;

fn refused(detail: impl std::fmt::Display) -> JsError {
    JsError::new(&detail.to_string())
}

fn library() -> &'static Path {
    Path::new("wasm")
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

    /// The rows after the steps of a recipe without a model, as JSON.
    pub fn rows(&self) -> Option<String> {
        self.0.rows().map(Value::to_string)
    }

    /// What these runs say to the user, each text once.
    pub fn warnings(&self) -> Vec<String> {
        warnings_of(&self.0, &Value::Null)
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
        calibration: Option<String>,
        archive: Option<Vec<u8>>,
    ) -> Result<Self, JsError> {
        let calibration = match archive {
            Some(bytes) => {
                let budget = N4aMemoryBudget::host_allocator();
                let file = open_owned_n4a_bytes(bytes.into(), budget);
                let file = file.map_err(|error| refused(error.for_file("This file")))?;
                PredictionCalibration::of_file(&file)
            }
            None => {
                let text = calibration.unwrap_or_default();
                PredictionCalibration::from_value(serde_json::from_str(&text).map_err(refused)?)
            }
        };
        let calibration = calibration.map_err(refused)?;
        self.0.calibrated(&calibration).map(Self).map_err(refused)
    }
}

/// A fitted model.
#[wasm_bindgen]
pub struct ModelHandle(OpenModel);

/// A request with the numbers of its rows beside it: `x` has the rows of `cols` columns, one after
/// the other.
fn given_rows(
    request: &str,
    x: Option<Vec<f64>>,
    cols: usize,
) -> Result<(Value, Option<NumericMatrix>), JsError> {
    let x = x.map(|values| NumericMatrix {
        rows: values.len() / cols.max(1),
        cols,
        values: values.into(),
    });
    Ok((serde_json::from_str(request)?, x))
}

#[wasm_bindgen]
impl ModelHandle {
    /// The bytes of a model file.
    pub fn of_file(bytes: Vec<u8>) -> Result<Self, JsError> {
        let opened = OpenModel::of_bytes(bytes, None, "This file");
        opened.map(Self).map_err(refused)
    }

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

    /// Predict the rows of `request`, as JSON.
    #[allow(clippy::too_many_arguments)]
    pub fn predict(
        &self,
        request: &str,
        x: Option<Vec<f64>>,
        cols: usize,
        run_id: &str,
        host: Option<Function>,
        javascript: bool,
    ) -> Result<String, JsError> {
        let (request, x) = given_rows(request, x, cols)?;
        let ask = || self.0.predict(request, x, library(), run_id);
        Ok(attempt(host, javascript, ask)?.to_string())
    }

    /// The same predictions as results: with their scores when the rows have measured values.
    #[allow(clippy::too_many_arguments)]
    pub fn predictions(
        &self,
        request: &str,
        x: Option<Vec<f64>>,
        cols: usize,
        run_id: &str,
        host: Option<Function>,
        javascript: bool,
    ) -> Result<ResultsHandle, JsError> {
        let (request, x) = given_rows(request, x, cols)?;
        let ask = || self.0.predictions(request, x, library(), run_id);
        attempt(host, javascript, ask).map(ResultsHandle)
    }

    /// The rows after the fitted steps, given as for `predict`. `step` in the request names one.
    #[allow(clippy::too_many_arguments)]
    pub fn transform(
        &self,
        request: &str,
        x: Option<Vec<f64>>,
        cols: usize,
        run_id: &str,
        host: Option<Function>,
        javascript: bool,
    ) -> Result<String, JsError> {
        let (request, x) = given_rows(request, x, cols)?;
        let ask = || self.0.transform(request, x, library(), run_id);
        Ok(attempt(host, javascript, ask)?.to_string())
    }

    pub fn explain(
        &self,
        request: &str,
        run_id: &str,
        host: Option<Function>,
        javascript: bool,
    ) -> Result<String, JsError> {
        let request = serde_json::from_str(request)?;
        let ask = || self.0.explain(request, library(), run_id);
        Ok(attempt(host, javascript, ask)?.to_string())
    }

    /// `[calibration, file]`: the calibration of this model as JSON and, with `file`, the bytes of
    /// its `.n4a` file with the calibration.
    pub fn calibrate(
        &self,
        request: &str,
        file: bool,
        run_id: &str,
        host: Option<Function>,
        javascript: bool,
    ) -> Result<Array, JsError> {
        let request = serde_json::from_str(request)?;
        let destination = file.then(|| Path::new("model.n4a"));
        let ask = || self.0.calibrate(request, destination, library(), run_id);
        let answer = attempt(host, javascript, ask)?.to_string();
        Ok(Array::of2(&answer.into(), &crate::conformal::written()))
    }

    /// How the predictions of this model change with its spectra, as JSON.
    pub fn robustness(
        &self,
        request: &str,
        run_id: &str,
        host: Option<Function>,
        javascript: bool,
    ) -> Result<String, JsError> {
        let request = serde_json::from_str(request)?;
        let ask = || self.0.robustness(request, library(), run_id);
        Ok(attempt(host, javascript, ask)?.to_string())
    }

    /// Whether the run of this model trained on `dataset`, a record as JSON.
    pub fn trained_on(&self, dataset: &str) -> Result<bool, JsError> {
        let dataset = serde_json::from_str(dataset)?;
        self.0.trained_on(&dataset).map_err(refused)
    }

    /// The columns of the sources `given` that hold the bands of the training, as JSON.
    pub fn training_columns(&self, request: &str) -> Result<String, JsError> {
        let found = self.0.training_columns(serde_json::from_str(request)?);
        found.map(|found| found.to_string()).map_err(refused)
    }

    /// `[results, model, warnings]`: a full training gives results, and a transfer one model.
    pub fn retrain(
        &self,
        request: &str,
        run_id: &str,
        host: Option<Function>,
        javascript: bool,
    ) -> Result<Array, JsError> {
        let request = serde_json::from_str(request)?;
        let made = attempt(host, javascript, || {
            self.0.retrain(request, library(), run_id)
        })?;
        Ok(match made {
            Retrained::Run(results) => {
                let warnings = warnings_of(&results, &Value::Null);
                Array::of3(
                    &ResultsHandle(results).into(),
                    &JsValue::UNDEFINED,
                    &texts(warnings),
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

    /// The steps before the model, as JSON.
    pub fn steps(&self) -> Result<String, JsError> {
        Ok(json!(self.0.steps().map_err(refused)?).to_string())
    }

    /// The fitted model without the other steps, as its host stored it. `fold` names the one of a
    /// fold.
    pub fn fitted_model(&self, fold: Option<String>) -> Result<Vec<u8>, JsError> {
        Ok(self.0.fitted_model(fold.as_deref()).map_err(refused)?.to_vec())
    }
}

/// `[results, warnings]` of a recipe, or of several, on one dataset or several. With `follow`, the
/// host also receives each finished task and trial. Its error stops the run, and so does `false`
/// after a trial.
#[wasm_bindgen]
pub fn run_pipeline(
    request: &str,
    source: &str,
    run_id: &str,
    host: Function,
    follow: bool,
    javascript: bool,
) -> Result<Array, JsError> {
    let record = serde_json::from_str(request)?;
    let run = || crate::pipeline_workflow::run(&record, source, library(), run_id);
    let (results, call) = attempt(Some(host), javascript, || {
        let (output, states) = beside(Vec::new(), || if follow { followed(run) } else { run() });
        let output = output?;
        let call = output.record["warnings"].clone();
        Ok::<_, RunError>((OpenResults::of_run(output, states), call))
    })?;
    let warnings = texts(warnings_of(&results, &call));
    Ok(Array::of2(&ResultsHandle(results).into(), &warnings))
}

/// The warnings of a call and those of its runs, each one once.
fn warnings_of(results: &OpenResults, call: &Value) -> Vec<String> {
    let call = call.as_array().into_iter().flatten();
    let call = call.filter_map(|text| text.as_str().map(str::to_owned));
    let runs = results.results().stores.iter();
    let runs = runs.flat_map(|store| store.run.warnings.iter().cloned());
    let every = call
        .chain(runs)
        .collect::<std::collections::BTreeSet<String>>();
    every.into_iter().collect()
}

fn texts(all: Vec<String>) -> JsValue {
    all.into_iter().map(JsValue::from).collect::<Array>().into()
}

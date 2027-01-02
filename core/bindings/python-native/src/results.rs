//! The results of runs and their fitted models, as objects that Python holds. Questions and answers
//! cross as in every language: a small JSON text, and a frame of tables.
use std::path::{Path, PathBuf};

use dag_ml_core::NumericMatrix;
use nirs4all::ask::read_frame;
use nirs4all::conformal_rows::PredictionCalibration;
use nirs4all::given_results::of_frame;
use nirs4all::native_workspace::{self, Pins};
use nirs4all::open_model::{OpenModel, Retrained};
use nirs4all::open_results::OpenResults;
use nirs4all::runs::RunError;
use pyo3::{buffer::PyBuffer, prelude::*, types::PyBytes};
use serde_json::{json, Value};

use crate::methods::{fill_matrices, parse_strict_value, serialize_json};

fn refused(detail: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(detail.to_string())
}

/// Results to ask, with the fitted models behind them.
#[pyclass(frozen, module = "nirs4all_core._native")]
pub(crate) struct ResultsHandle(OpenResults);

#[pymethods]
impl ResultsHandle {
    /// A folder of results, or a model file with the results that it holds.
    #[staticmethod]
    fn open(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let opened = py.detach(|| OpenResults::open(&path));
        opened.map(Self).map_err(refused)
    }

    /// The runs of a workspace that `filter`, as JSON, keeps.
    #[staticmethod]
    fn of_workspace(py: Python<'_>, path: PathBuf, filter: &str) -> PyResult<Self> {
        let filter = parse_strict_value(filter, "filter of a workspace")?;
        let opened = py.detach(|| OpenResults::of_workspace(&path, &filter));
        opened.map(Self).map_err(refused)
    }

    /// The predictions of another program, as the frame of a table.
    #[staticmethod]
    fn predictions(frame: &[u8]) -> PyResult<Self> {
        let store = of_frame(&read_frame(frame).map_err(refused)?).map_err(refused)?;
        Ok(Self(OpenResults::of_predictions(store)))
    }

    /// The predictions that a workspace keeps under `name`. `pins`, as JSON, is the state of the
    /// workspace that the reader saw.
    #[staticmethod]
    fn saved_predictions(path: PathBuf, pins: &str, name: &str) -> PyResult<Self> {
        let pins: Pins = serde_json::from_str(pins).map_err(refused)?;
        let found = native_workspace::load_predictions(&path, &pins, name).map_err(refused)?;
        let store = found
            .stores
            .first()
            .ok_or_else(|| refused("no predictions"))?;
        Ok(Self(OpenResults::of_predictions((**store).clone())))
    }

    #[staticmethod]
    fn join(parts: Vec<PyRef<'_, Self>>) -> Self {
        let parts = parts.iter().map(|part| &part.0).collect::<Vec<_>>();
        Self(OpenResults::join(&parts))
    }

    /// The frame of the answer. `hosts` can hold the operator that draws a chart.
    #[pyo3(signature = (question, hosts = Vec::new()))]
    fn ask<'py>(
        &self,
        py: Python<'py>,
        question: &str,
        hosts: Vec<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let question = serde_json::from_str(question).map_err(refused)?;
        let answer = crate::host::attempt(py, hosts, || self.0.ask(&question))?;
        let frame = nirs4all::ask::frame(&answer.map_err(refused)?);
        Ok(PyBytes::new(py, &frame))
    }

    /// The fitted model with this id, or the one that `best` predicts with.
    #[pyo3(signature = (id = None))]
    fn model(&self, id: Option<&str>) -> PyResult<ModelHandle> {
        self.0.model(id).map(ModelHandle).map_err(refused)
    }

    /// The rows after the steps of a recipe without a model, as JSON.
    fn rows(&self) -> PyResult<Option<String>> {
        self.0.rows().map(serialize_json).transpose()
    }

    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        py.detach(|| self.0.save(&path)).map_err(refused)
    }

    /// These results with the predictions of another program beside them. `said` names them, as
    /// JSON.
    fn add(&self, given: PyRef<'_, Self>, said: &str) -> PyResult<Self> {
        let said = serde_json::from_str(said).map_err(refused)?;
        self.0.add(&given.0, &said).map(Self).map_err(refused)
    }

    /// These predictions with measured values, from the frame of a table.
    fn with_measured(&self, frame: &[u8]) -> PyResult<Self> {
        let measured = read_frame(frame).map_err(refused)?;
        self.0.with_measured(&measured).map(Self).map_err(refused)
    }

    /// These predictions with the intervals of a calibration, as JSON.
    fn calibrated(&self, calibration: &str) -> PyResult<Self> {
        let calibration = parse_strict_value(calibration, "calibration")?;
        let calibration = PredictionCalibration::open(calibration).map_err(refused)?;
        self.0.calibrated(&calibration).map(Self).map_err(refused)
    }
}

/// A fitted model.
#[pyclass(frozen, module = "nirs4all_core._native")]
pub(crate) struct ModelHandle(pub(crate) OpenModel);

#[pymethods]
impl ModelHandle {
    /// A model file, or the model of a folder of results.
    #[staticmethod]
    #[pyo3(signature = (path, id = None))]
    fn open(py: Python<'_>, path: PathBuf, id: Option<&str>) -> PyResult<Self> {
        let opened = py.detach(|| OpenModel::open(&path, id));
        opened.map(Self).map_err(refused)
    }

    /// The kind of the model, its name, its configuration and its classes, as JSON.
    fn facts(&self) -> PyResult<String> {
        serialize_json(&self.0.facts())
    }

    /// Predict the rows of `request`. Its `x` is a list of rows, or `{"matrix": number}` for one
    /// of `matrices`, as rows of float64.
    #[pyo3(signature = (request, library, run_id, hosts = Vec::new(), matrices = Vec::new()))]
    fn predict(
        &self,
        py: Python<'_>,
        request: &str,
        library: PathBuf,
        run_id: &str,
        hosts: Vec<Bound<'_, PyAny>>,
        matrices: Vec<PyBuffer<f64>>,
    ) -> PyResult<String> {
        self.rows_through(py, request, hosts, matrices, |request, x| {
            self.0.predict(request, x, &library, run_id)
        })
    }

    /// The same predictions as results: with their scores when the rows have measured values.
    #[pyo3(signature = (request, library, run_id, hosts = Vec::new(), matrices = Vec::new()))]
    fn predictions(
        &self,
        py: Python<'_>,
        request: &str,
        library: PathBuf,
        run_id: &str,
        hosts: Vec<Bound<'_, PyAny>>,
        matrices: Vec<PyBuffer<f64>>,
    ) -> PyResult<ResultsHandle> {
        let (request, x) = given_rows(py, request, &matrices)?;
        let ask = || self.0.predictions(request, x, &library, run_id);
        crate::host::run_with(py, hosts, ask).map(ResultsHandle)
    }

    /// Calibrate the intervals of this model. With `destination`, its `.n4a` file holds them.
    #[pyo3(signature = (request, library, run_id, destination = None, hosts = Vec::new(), matrices = Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn calibrate(
        &self,
        py: Python<'_>,
        request: &str,
        library: PathBuf,
        run_id: &str,
        destination: Option<PathBuf>,
        hosts: Vec<Bound<'_, PyAny>>,
        matrices: Vec<PyBuffer<f64>>,
    ) -> PyResult<String> {
        let mut request = parse_strict_value(request, "calibration request")?;
        fill_matrices(py, &mut request, &matrices)?;
        let destination = destination.as_deref();
        let ask = || self.0.calibrate(request, destination, &library, run_id);
        serialize_json(&crate::host::attempt(py, hosts, ask)?.map_err(refused)?)
    }

    /// How the predictions of this model change with its spectra, as JSON.
    #[pyo3(signature = (request, library, run_id, hosts = Vec::new(), matrices = Vec::new()))]
    fn robustness(
        &self,
        py: Python<'_>,
        request: &str,
        library: PathBuf,
        run_id: &str,
        hosts: Vec<Bound<'_, PyAny>>,
        matrices: Vec<PyBuffer<f64>>,
    ) -> PyResult<String> {
        let mut request = parse_strict_value(request, "robustness request")?;
        fill_matrices(py, &mut request, &matrices)?;
        let ask = || self.0.robustness(request, &library, run_id);
        serialize_json(&crate::host::attempt(py, hosts, ask)?.map_err(refused)?)
    }

    /// The rows after the fitted steps, given as for `predict`. `step` in the request names one.
    #[pyo3(signature = (request, library, run_id, hosts = Vec::new(), matrices = Vec::new()))]
    fn transform(
        &self,
        py: Python<'_>,
        request: &str,
        library: PathBuf,
        run_id: &str,
        hosts: Vec<Bound<'_, PyAny>>,
        matrices: Vec<PyBuffer<f64>>,
    ) -> PyResult<String> {
        self.rows_through(py, request, hosts, matrices, |request, x| {
            self.0.transform(request, x, &library, run_id)
        })
    }

    /// Explain the predictions of the rows of `request`, given as for `predict`.
    #[pyo3(signature = (request, library, run_id, hosts = Vec::new(), matrices = Vec::new()))]
    fn explain(
        &self,
        py: Python<'_>,
        request: &str,
        library: PathBuf,
        run_id: &str,
        hosts: Vec<Bound<'_, PyAny>>,
        matrices: Vec<PyBuffer<f64>>,
    ) -> PyResult<String> {
        self.rows_through(py, request, hosts, matrices, |mut request, x| {
            if let Some(x) = x {
                request["x"] = x.values.chunks(x.cols.max(1)).collect();
            }
            self.0.explain(request, &library, run_id)
        })
    }

    /// The columns of sources that the training rows had. `request` has the sources `given`,
    /// without their values.
    fn training_columns(&self, request: &str) -> PyResult<String> {
        let request = parse_strict_value(request, "sources of a dataset")?;
        serialize_json(&self.0.training_columns(request).map_err(refused)?)
    }

    /// Whether the run of this model trained on `dataset`, a record as JSON.
    fn trained_on(&self, py: Python<'_>, dataset: &str) -> PyResult<bool> {
        let dataset = parse_strict_value(dataset, "dataset")?;
        py.detach(|| self.0.trained_on(&dataset)).map_err(refused)
    }

    /// Train again. A full training gives results, and a transfer one model with the warnings of
    /// its fit.
    #[pyo3(signature = (request, library, run_id, hosts = Vec::new(), matrices = Vec::new()))]
    fn retrain(
        &self,
        py: Python<'_>,
        request: &str,
        library: PathBuf,
        run_id: &str,
        hosts: Vec<Bound<'_, PyAny>>,
        matrices: Vec<PyBuffer<f64>>,
    ) -> PyResult<(Option<ResultsHandle>, Option<Self>, Vec<String>)> {
        let mut request = parse_strict_value(request, "training request")?;
        fill_matrices(py, &mut request, &matrices)?;
        let made = crate::host::run_with(py, hosts, || self.0.retrain(request, &library, run_id));
        Ok(match made? {
            Retrained::Run(results) => (Some(ResultsHandle(results)), None, Vec::new()),
            Retrained::Model(model, warnings) => (None, Some(Self(model)), warnings),
        })
    }

    /// Write the `.n4a` file of the model. `contents` is a preset, a list or an object as JSON. The
    /// answer says what the file holds.
    fn export(&self, py: Python<'_>, path: PathBuf, contents: &str) -> PyResult<String> {
        let contents = serde_json::from_str(contents).map_err(refused)?;
        let receipt = py.detach(|| self.0.export(&path, &contents));
        serialize_json(&receipt.map_err(refused)?)
    }

    /// The steps before the model, as JSON.
    fn steps(&self) -> PyResult<String> {
        serialize_json(&self.0.steps().map_err(refused)?)
    }

    /// The fitted object of the step `node`, as its host stored it. `None` for a step that learns
    /// nothing.
    fn fitted_step<'py>(
        &self,
        py: Python<'py>,
        node: &str,
    ) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let state = self.0.fitted_step(node).map_err(refused)?;
        Ok(state.map(|state| PyBytes::new(py, &state)))
    }

    /// The fitted model without the other steps, as its host stored it. `fold` names the model of
    /// one fold.
    #[pyo3(signature = (fold = None))]
    fn fitted_model<'py>(
        &self,
        py: Python<'py>,
        fold: Option<&str>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let state = self.0.fitted_model(fold).map_err(refused)?;
        Ok(PyBytes::new(py, &state))
    }
}

impl ModelHandle {
    /// The answer of `ask`, as JSON, for a request whose `x` can be one of `matrices`.
    fn rows_through(
        &self,
        py: Python<'_>,
        request: &str,
        hosts: Vec<Bound<'_, PyAny>>,
        matrices: Vec<PyBuffer<f64>>,
        ask: impl FnOnce(Value, Option<NumericMatrix>) -> Result<Value, RunError> + Send,
    ) -> PyResult<String> {
        let (request, x) = given_rows(py, request, &matrices)?;
        let answer = crate::host::run_with(py, hosts, || ask(request, x))?;
        serialize_json(&answer)
    }
}

/// A request with the `matrices` of its dataset, and the one that is its `x`.
fn given_rows(
    py: Python<'_>,
    request: &str,
    matrices: &[PyBuffer<f64>],
) -> PyResult<(Value, Option<NumericMatrix>)> {
    let mut request = parse_strict_value(request, "rows for a model")?;
    fill_matrices(py, &mut request, matrices)?;
    let x = match request["x"]["matrix"].as_u64() {
        Some(number) => {
            let matrix = matrices.get(number as usize);
            let matrix = matrix.ok_or_else(|| refused("the request names an absent matrix"))?;
            let [rows, cols] = *matrix.shape() else {
                return Err(refused("a matrix has rows and columns"));
            };
            let values = matrix.to_vec(py)?;
            Some(NumericMatrix {
                values: values.into(),
                rows,
                cols,
            })
        }
        None => None,
    };
    Ok((request, x))
}

/// Run a recipe, or several, on one dataset or several. `hosts` run the operators that Methods
/// does not have, one for each language. `progress` receives each finished task, and `trials` the
/// finished trials of a search after each new one. `matrices` are the sources whose `values` are
/// `{"matrix": number}`, as rows of float64.
///
/// The second answer is a JSON text with what is of this call only: the descriptions of its chart
/// steps by run, and its warnings. The results do not keep them.
#[pyfunction]
#[pyo3(signature = (request, source_id, library, run_id, hosts = Vec::new(), progress = None, matrices = Vec::new(), trials = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_pipeline(
    py: Python<'_>,
    request: &str,
    source_id: &str,
    library: &str,
    run_id: &str,
    hosts: Vec<Bound<'_, PyAny>>,
    progress: Option<Py<PyAny>>,
    matrices: Vec<PyBuffer<f64>>,
    trials: Option<Py<PyAny>>,
) -> PyResult<(ResultsHandle, String)> {
    let mut record = parse_strict_value(request, "pipeline request")?;
    fill_matrices(py, &mut record, &matrices)?;
    let run = || nirs4all::pipeline_workflow::run(&record, source_id, Path::new(library), run_id);
    let (mut output, states) = crate::host::run_watched(py, hosts, progress, trials, || {
        let (output, states) = nirs4all::run_states::beside(Vec::new(), run);
        Ok((output?, states))
    })?;
    let warnings = match output.record["runs"].is_array() {
        true => output.record["warnings"].clone(),
        false => json!([]),
    };
    let runs = match output.record.get_mut("runs").and_then(Value::as_array_mut) {
        Some(runs) => runs.iter_mut().collect::<Vec<_>>(),
        None => vec![&mut output.record],
    };
    let charts = runs.into_iter().enumerate().filter_map(|(at, run)| {
        let charts = run.get_mut("charts")?.take();
        let id = output.stores.get(at).map(|store| json!(store.run.id));
        Some(json!({"run": id.unwrap_or_else(|| run["run_id"].clone()), "charts": charts}))
    });
    let call = json!({"charts": charts.collect::<Vec<_>>(), "warnings": warnings});
    let results = ResultsHandle(OpenResults::of_run(output, states));
    Ok((results, serialize_json(&call)?))
}

/// The library of Methods for the questions of this process.
#[pyfunction]
fn use_library(path: PathBuf) -> PyResult<()> {
    let made = nirs4all::methods::configure_methods_runtime_for_source(&path);
    made.map(|_| ()).map_err(refused)
}

/// The calibration of a `.n4a` file, as JSON.
#[pyfunction]
fn read_calibration(path: PathBuf) -> PyResult<String> {
    let calibration = PredictionCalibration::open(json!(path)).map_err(refused)?;
    serialize_json(&calibration)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ResultsHandle>()?;
    module.add_class::<ModelHandle>()?;
    module.add_function(wrap_pyfunction!(use_library, module)?)?;
    module.add_function(wrap_pyfunction!(read_calibration, module)?)?;
    module.add_function(wrap_pyfunction!(run_pipeline, module)?)
}

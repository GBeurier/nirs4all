//! Models of a DAG-ML recipe outside their run: their file, their training on new rows and
//! their predictions.
use super::*;
use dag_ml_core::StateBytes;
use nirs4all::n4a_owner_native::{
    host_model, host_step, model_steps, predict_rows, retrain_model, transform_rows, ModelFile,
    ModelSource,
};
use pyo3::pybacked::PyBackedBytes;

fn refused(detail: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(detail.to_string())
}

/// What the file at `path` holds: `run`, `fit`, or `None` when another part made it. A file
/// that is no container of this version has a reader of its own, which says what is wrong.
#[pyfunction]
fn model_file(py: Python<'_>, path: std::path::PathBuf) -> PyResult<Option<&'static str>> {
    let budget = memory_budget(None);
    let file = py.detach(|| nirs4all::n4a_file::open_n4a_file(&path, budget));
    match file {
        Ok(file) => Ok(ModelFile::of(file.manifest()).map(ModelFile::name)),
        Err(error @ N4aError::Memory(_)) => Err(core_error(error)),
        Err(_) => Ok(None),
    }
}

/// Train `model`, the record of a run as JSON or the bytes of an archive, on `record`. The
/// answer is the archive of the new model, and what the fit warns of. `states` are the fitted
/// states of the record of a run, whose JSON has `null` for each one.
#[pyfunction]
#[pyo3(signature = (model, record, mode, new_model, library, run_id, hosts = Vec::new(), states = Vec::new(), random_state = None))]
#[allow(clippy::too_many_arguments)]
fn retrain_model_archive<'py>(
    py: Python<'py>,
    model: &Bound<'_, PyAny>,
    record: &str,
    mode: &str,
    new_model: Option<&str>,
    library: &str,
    run_id: &str,
    hosts: Vec<Bound<'_, PyAny>>,
    states: Vec<PyBackedBytes>,
    random_state: Option<u64>,
) -> PyResult<(Bound<'py, PyBytes>, Vec<String>)> {
    let budget = memory_budget(None);
    let (run, archive) = match model.cast::<PyBytes>() {
        Ok(bytes) => (
            None,
            Some(open_caller_bytes(bytes.as_bytes(), budget).map_err(core_error)?),
        ),
        Err(_) => (
            Some(serde_json::from_str(model.extract()?).map_err(refused)?),
            None,
        ),
    };
    let states = states.into_iter().map(StateBytes::from_owner).collect();
    let train = || {
        let source = match (&run, &archive) {
            (Some(run), _) => ModelSource::Run(run),
            (_, Some(archive)) => ModelSource::Archive(archive),
            _ => unreachable!("one of the two"),
        };
        let mode = RetrainMode::parse(mode, new_model, budget).map_err(|e| e.to_string())?;
        let (record, library) = (record.as_bytes(), library.as_ref());
        let trained = retrain_model(source, record, mode, random_state, library, run_id);
        trained.map_err(|error| error.to_string())
    };
    let train = || nirs4all::run_states::beside(states, train).0;
    let made = host::attempt(py, hosts, train)?.map_err(refused)?;
    let archive = made.container.into_archive_bytes();
    let bytes = materialize(py, &archive, archive.len() as u64, budget)?;
    Ok((bytes, made.warnings))
}

/// Predict `rows`, a `dataset` or a matrix `x`, with the model of an archive, as `predict_pipeline_json`.
#[pyfunction]
#[pyo3(signature = (archive, rows, library, run_id, hosts = Vec::new()))]
fn predict_model_json(
    py: Python<'_>,
    archive: &[u8],
    rows: &str,
    library: &str,
    run_id: &str,
    hosts: Vec<Bound<'_, PyAny>>,
) -> PyResult<String> {
    let archive = open_caller_bytes(archive, memory_budget(None)).map_err(core_error)?;
    let rows = serde_json::from_str(rows).map_err(refused)?;
    host::attempt(py, hosts, || {
        let answer = predict_rows(&archive, &rows, library.as_ref(), run_id);
        answer.map_err(|error| error.to_string())
    })?
    .map(|answer| answer.to_string())
    .map_err(refused)
}

/// `rows` after the fitted steps of the model of an archive, as `transform_pipeline_json`.
#[pyfunction]
#[pyo3(signature = (archive, rows, library, run_id, hosts = Vec::new()))]
fn transform_model_json(
    py: Python<'_>,
    archive: &[u8],
    rows: &str,
    library: &str,
    run_id: &str,
    hosts: Vec<Bound<'_, PyAny>>,
) -> PyResult<String> {
    let archive = open_caller_bytes(archive, memory_budget(None)).map_err(core_error)?;
    let rows: serde_json::Value = serde_json::from_str(rows).map_err(refused)?;
    host::attempt(py, hosts, || {
        let answer = transform_rows(&archive, rows, library.as_ref(), run_id);
        answer.map_err(|error| error.to_string())
    })?
    .map(|answer| answer.to_string())
    .map_err(refused)
}

/// The steps before the model of an archive, as `results-read` gives those of a run.
#[pyfunction]
fn model_steps_json(archive: &[u8]) -> PyResult<String> {
    let archive = open_caller_bytes(archive, memory_budget(None)).map_err(core_error)?;
    let steps = model_steps(&archive).map_err(refused)?;
    serde_json::to_string(&steps).map_err(refused)
}

/// The object of the host that is the fitted step `node` of `model`, the record of a run as JSON
/// or the bytes of an archive. `None` for a step of Methods. `states` are as for
/// `retrain_model_archive`.
#[pyfunction]
#[pyo3(signature = (model, node, states = Vec::new()))]
fn host_step_state<'py>(
    py: Python<'py>,
    model: &Bound<'_, PyAny>,
    node: &str,
    states: Vec<PyBackedBytes>,
) -> PyResult<Option<Bound<'py, PyBytes>>> {
    let state = match model.cast::<PyBytes>() {
        Ok(bytes) => {
            let archive = open_caller_bytes(bytes.as_bytes(), memory_budget(None));
            host_step(ModelSource::Archive(&archive.map_err(core_error)?), node)
        }
        Err(_) => {
            let run = serde_json::from_str(model.extract()?).map_err(refused)?;
            let states = states.into_iter().map(StateBytes::from_owner).collect();
            let read = || host_step(ModelSource::Run(&run), node);
            nirs4all::run_states::beside(states, read).0
        }
    };
    let state = state.map_err(refused)?;
    Ok(state.map(|state| PyBytes::new(py, &state)))
}

/// The object of the host that is the fitted model of a run, as this host stored it.
/// `states` are as for `retrain_model_archive`.
#[pyfunction]
fn host_model_state<'py>(
    py: Python<'py>,
    run: &str,
    states: Vec<PyBackedBytes>,
) -> PyResult<Bound<'py, PyBytes>> {
    let run = serde_json::from_str(run).map_err(refused)?;
    let states = states.into_iter().map(StateBytes::from_owner).collect();
    let (state, _) = nirs4all::run_states::beside(states, || host_model(&run));
    Ok(PyBytes::new(py, &state.map_err(refused)?))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(model_file, module)?)?;
    module.add_function(wrap_pyfunction!(retrain_model_archive, module)?)?;
    module.add_function(wrap_pyfunction!(predict_model_json, module)?)?;
    module.add_function(wrap_pyfunction!(transform_model_json, module)?)?;
    module.add_function(wrap_pyfunction!(model_steps_json, module)?)?;
    module.add_function(wrap_pyfunction!(host_step_state, module)?)?;
    module.add_function(wrap_pyfunction!(host_model_state, module)?)
}

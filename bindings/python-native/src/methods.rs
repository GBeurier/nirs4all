//! Recipe execution, Methods procedures and operator descriptions.
use std::collections::BTreeMap;

use dag_ml_core::{DagMlError as CoreDagMlError, SampleId};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::Value;

fn parse_strict_json<T>(json: &str, label: &str) -> PyResult<T>
where
    T: DeserializeOwned + Serialize,
{
    dag_ml_core::deserialize_external_contract(
        json,
        label,
        dag_ml_core::DagMlError::CampaignValidation,
    )
    .map_err(py_core_error)
}

/// [`parse_strict_json`] of a record that stays JSON. The record of a run is large, and has no
/// second form to compare with.
fn parse_strict_value(json: &str, label: &str) -> PyResult<serde_json::Value> {
    dag_ml_core::canonical::parse_typed_json(json).map_err(|error| {
        let refusal = format!("{label} is not a strict TCV1 JSON document: {error}");
        py_core_error(dag_ml_core::DagMlError::CampaignValidation(refusal))
    })?;
    serde_json::from_str(json).map_err(py_serde_error)
}

fn serialize_json<T: Serialize>(value: &T) -> PyResult<String> {
    serde_json::to_string(value).map_err(py_serde_error)
}

#[pyfunction]
pub fn methods_pls_role_pipeline_contract_json(params_json: &str) -> PyResult<String> {
    dag_ml_core::canonical::parse_typed_json(params_json)
        .map_err(|e| py_core_error(dag_ml_core::DagMlError::RuntimeValidation(e.to_string())))?;
    let params: BTreeMap<String, Value> =
        serde_json::from_str(params_json).map_err(|e| py_core_error(e.into()))?;
    let contract =
        nirs4all::methods::methods_pls_role_pipeline_contract(&params).map_err(py_core_error)?;
    serde_json::to_string(&contract).map_err(|e| py_core_error(e.into()))
}

#[pyfunction]
pub fn inspect_methods_role_pipeline_params_json(
    payload_bytes: Vec<u8>,
    methods_library_path: &str,
) -> PyResult<String> {
    let runtime =
        runtime_from_source(std::path::Path::new(methods_library_path)).map_err(py_core_error)?;
    let inspected =
        nirs4all::methods::inspect_methods_role_pipeline_params(&payload_bytes, &runtime)
            .map_err(py_core_error)?;
    serde_json::to_string(&inspected).map_err(|e| py_core_error(e.into()))
}

/// Write each matrix of the caller where the request names it.
fn fill_matrices(
    py: Python<'_>,
    request: &mut serde_json::Value,
    matrices: &[pyo3::buffer::PyBuffer<f64>],
) -> PyResult<()> {
    let invalid = pyo3::exceptions::PyValueError::new_err::<&str>;
    if let Some(items) = request.get_mut("datasets").and_then(Value::as_array_mut) {
        for item in items {
            fill_matrices(py, item, matrices)?;
        }
    }
    let records = request.as_object_mut().into_iter();
    let records = records.flat_map(|item| item.iter_mut());
    let records = records.filter(|(name, _)| {
        ["dataset", "score_data", "calibration_data", "test_data"].contains(&name.as_str())
    });
    let sources =
        records.filter_map(|(_, record)| record.pointer_mut("/dataset/sources")?.as_array_mut());
    for source in sources.flatten() {
        let array = &source["array"];
        let Some(number) = array["values"]["matrix"].as_u64() else {
            continue;
        };
        let matrix = matrices.get(number as usize);
        let matrix = matrix.ok_or_else(|| invalid("the request names an absent matrix"))?;
        let [rows, columns] = matrix.shape() else {
            return Err(invalid("a matrix has rows and columns"));
        };
        if array["shape"] != serde_json::json!([rows, columns]) || array["dtype"] != "float64" {
            return Err(invalid(
                "a matrix differs from the shape or the type of its source",
            ));
        }
        let (rows, columns) = (*rows, *columns);
        let cells = matrix.to_vec(py)?;
        let infinite = cells.iter().filter(|cell| cell.is_infinite()).count();
        if infinite > 0 {
            let name = &source["name"];
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "the source {name} has {infinite} infinite value(s): replace them, or write NaN where a value is missing"
            )));
        }
        // NaN is a missing value, which is null in a record.
        let row = |at: usize| serde_json::json!(cells[at * columns..(at + 1) * columns]);
        source["array"]["values"] = (0..rows).map(row).collect();
    }
    Ok(())
}

/// Reading a recipe for a run must leave the choice of the Methods library to the run.
#[pyfunction]
fn recipe_source<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyAny>> {
    let source = nirs4all::portable_execution::decode_definition(text)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(pythonize::pythonize(py, &source)?)
}

/// A list of steps or of recipes. Only the keys of Python objects are needed.
#[pyfunction]
fn is_recipe_list(items: &Bound<'_, PyAny>) -> PyResult<bool> {
    let items: Vec<Value> = pythonize::depythonize(items)?;
    Ok(nirs4all::runs::is_recipe_list(&items))
}

/// Execute the public IO-backed workflow without a CLI. `hosts` run the operators that
/// Methods does not have, one for each language. `progress` receives each finished task, and
/// `trials` the finished trials of `tuning` after each new one.
/// `matrices` are the sources whose `values` are `{"matrix": number}`, as rows of float64.
/// `states` are the fitted states of the records in the request, whose text has `null` for
/// each one. The answer is the JSON of the result, with the states that its records name.
#[pyfunction]
#[pyo3(signature = (request, source_id, library, run_id, hosts=Vec::new(), progress=None, matrices=Vec::new(), trials=None, states=Vec::new()))]
#[allow(clippy::too_many_arguments)]
fn run_pipeline_json<'py>(
    py: Python<'py>,
    request: &str,
    source_id: &str,
    library: &str,
    run_id: &str,
    hosts: Vec<Bound<'_, PyAny>>,
    progress: Option<Py<PyAny>>,
    matrices: Vec<pyo3::buffer::PyBuffer<f64>>,
    trials: Option<Py<PyAny>>,
    states: Vec<PyBackedBytes>,
) -> PyResult<crate::host::Answer<'py>> {
    let mut record = parse_strict_value(request, "pipeline request")?;
    fill_matrices(py, &mut record, &matrices)?;
    let answer = crate::host::beside(py, states, || {
        let output = crate::host::run_watched(py, hosts, progress, trials, || {
            nirs4all::pipeline_workflow::run(&record, source_id, library.as_ref(), run_id)
        })?;
        serialize_json(&output)
    });
    release_freed_memory();
    answer
}

/// Give the memory of a finished run back to the system. Its record was millions of small
/// values, whose pages glibc keeps although Python, with its own allocator, cannot use them.
fn release_freed_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> std::ffi::c_int;
        }
        // SAFETY: a function of glibc without a condition on its caller.
        unsafe { malloc_trim(0) };
    }
}

/// Merge the inputs of a Python dataset with the domains that IO read.
#[pyfunction]
fn dataset_operands(current: &str, given: &str) -> PyResult<String> {
    let mut item = serde_json::json!({"operands": parse_strict_value(current, "operands")?});
    nirs4all::dataset_read::add_operands(&mut item, parse_strict_value(given, "operands")?)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    serialize_json(&item["operands"])
}

/// The results of one or several runs. It answers the requests of `results`.
#[pyclass(frozen)]
struct ResultsReader(nirs4all::results::ResultsReader);

#[pymethods]
impl ResultsReader {
    #[new]
    fn new(results: &str) -> PyResult<Self> {
        nirs4all::results::ResultsReader::from_json(results)
            .map(Self)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    fn read(&self, request: &str) -> PyResult<String> {
        let request = parse_strict_json(request, "results request")?;
        let rows = nirs4all::read_run::answer(request, |request| self.0.read(request));
        serialize_json(&rows.map_err(pyo3::exceptions::PyValueError::new_err)?)
    }
}

/// Predict new rows with a stored pipeline. Its `x` is a list of rows, or `{"matrix": number}`
/// for one of `matrices`, as rows of float64. `states` are as for `run_pipeline_json`.
#[pyfunction]
#[pyo3(signature = (request, library, run_id, hosts=Vec::new(), matrices=Vec::new(), states=Vec::new()))]
fn predict_pipeline_json(
    py: Python<'_>,
    request: &str,
    library: &str,
    run_id: &str,
    hosts: Vec<Bound<'_, PyAny>>,
    matrices: Vec<pyo3::buffer::PyBuffer<f64>>,
    states: Vec<PyBackedBytes>,
) -> PyResult<String> {
    use nirs4all::pipeline_workflow::{predict, predict_pipeline_matrix};
    on_rows(py, request, hosts, matrices, states, |record, x| {
        Ok(match x {
            Some(x) => predict_pipeline_matrix(record, x, library.as_ref(), run_id)?,
            None => predict(record, library.as_ref(), run_id)?,
        })
    })
}

/// New rows after the fitted steps of a stored pipeline. The arguments are those of
/// `predict_pipeline_json`, and the request has an optional `step`.
#[pyfunction]
#[pyo3(signature = (request, library, run_id, hosts=Vec::new(), matrices=Vec::new(), states=Vec::new()))]
fn transform_pipeline_json(
    py: Python<'_>,
    request: &str,
    library: &str,
    run_id: &str,
    hosts: Vec<Bound<'_, PyAny>>,
    matrices: Vec<pyo3::buffer::PyBuffer<f64>>,
    states: Vec<PyBackedBytes>,
) -> PyResult<String> {
    use nirs4all::pipeline_workflow::{transform, transform_pipeline_matrix};
    on_rows(py, request, hosts, matrices, states, |record, x| {
        Ok(match x {
            Some(x) => transform_pipeline_matrix(record, x, library.as_ref(), run_id)?,
            None => transform(record, library.as_ref(), run_id)?,
        })
    })
}

/// The answer of `ask` for a request whose `x` can be one of `matrices`.
fn on_rows(
    py: Python<'_>,
    request: &str,
    hosts: Vec<Bound<'_, PyAny>>,
    matrices: Vec<pyo3::buffer::PyBuffer<f64>>,
    states: Vec<PyBackedBytes>,
    ask: impl FnOnce(
            &serde_json::Value,
            Option<dag_ml_core::NumericMatrix>,
        ) -> Result<serde_json::Value, nirs4all::runs::RunError>
        + Send,
) -> PyResult<String> {
    let invalid = pyo3::exceptions::PyValueError::new_err::<&str>;
    let record = parse_strict_value(request, "rows for a pipeline")?;
    let mut given = None;
    if let Some(number) = record["x"]["matrix"].as_u64() {
        let matrix = matrices.get(number as usize);
        let matrix = matrix.ok_or_else(|| invalid("the request names an absent matrix"))?;
        let [rows, cols] = *matrix.shape() else {
            return Err(invalid("a matrix has rows and columns"));
        };
        let values = matrix.to_vec(py)?;
        given = Some(dag_ml_core::NumericMatrix { values, rows, cols });
    }
    let (answer, _) = crate::host::beside(py, states, || {
        let output = crate::host::run_with(py, hosts, || ask(&record, given))?;
        serialize_json(&output)
    })?;
    Ok(answer)
}

/// Explain the predictions of a stored pipeline, whose operators can belong to `hosts`.
/// `states` are as for `run_pipeline_json`.
#[pyfunction]
#[pyo3(signature = (request, library, run_id, hosts=Vec::new(), states=Vec::new()))]
fn explain_pipeline_json(
    py: Python<'_>,
    request: &str,
    library: &str,
    run_id: &str,
    hosts: Vec<Bound<'_, PyAny>>,
    states: Vec<PyBackedBytes>,
) -> PyResult<String> {
    let record = parse_strict_value(request, "pipeline explanation")?;
    let (answer, _) = crate::host::beside(py, states, || {
        let output = crate::host::run_with(py, hosts, || {
            use nirs4all::pipeline_workflow::explain;
            Ok(explain(&record, library.as_ref(), run_id)?)
        })?;
        serialize_json(&output)
    })?;
    Ok(answer)
}

/// Gather the requested population in Core before invoking the structured operation.
#[pyfunction]
fn run_numerical_procedure_json(py: Python<'_>, request: &str, library: &str) -> PyResult<String> {
    let request = parse_strict_json(request, "numerical procedure")?;
    runtime_from_source(library.as_ref()).map_err(py_core_error)?;
    let result = py
        .detach(|| nirs4all::procedure_charts::run_numerical_procedure(&request))
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
    serialize_json(&result)
}

#[pyfunction]
fn run_procedure_json(
    py: Python<'_>,
    source: &str,
    operation: &str,
    library: &str,
    package_id: &str,
) -> PyResult<String> {
    let source = parse_strict_json(source, "procedure source")?;
    let operation = parse_strict_json(operation, "procedure operation")?;
    runtime_from_source(library.as_ref()).map_err(py_core_error)?;
    let result = py
        .detach(|| nirs4all::procedure_charts::run_procedure(&source, &operation, package_id))
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
    serialize_json(&result.record)
}

/// Project native augmentation lineage to the identities minted by DAG.
#[pyfunction]
fn generated_sample_ids_json(node_id: &str, parents: &str, mixing: &str) -> PyResult<String> {
    let parents: Vec<SampleId> = parse_strict_json(parents, "parents")?;
    let mixing: Option<Vec<dag_ml_core::runtime::AugmentationMix>> =
        parse_strict_json(mixing, "mixing")?;
    if mixing
        .as_ref()
        .is_some_and(|rows| rows.len() != parents.len())
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "mixing count differs from parent count",
        ));
    }
    let node = dag_ml_core::NodeId::new(node_id).map_err(py_core_error)?;
    serialize_json(
        &dag_ml_core::runtime::generated_sample_ids(&node, &parents, mixing.as_deref())
            .map_err(py_core_error)?,
    )
}

#[pyfunction]
fn n4m_host_controller_specs_json(manifest_json: &str) -> PyResult<String> {
    let specs =
        nirs4all::methods::n4m_host_controller_specs(manifest_json).map_err(py_core_error)?;
    serde_json::to_string(&specs).map_err(py_serde_error)
}

/// `n4m:<method_id>` references of the X-only generic procedures of an n4m
/// method manifest, for a controller manifest's `terminal_procedures`.
#[pyfunction]
fn n4m_terminal_procedure_refs_json(manifest_json: &str) -> PyResult<String> {
    let refs =
        nirs4all::methods::n4m_terminal_procedure_refs(manifest_json).map_err(py_core_error)?;
    serde_json::to_string(&refs).map_err(py_serde_error)
}

/// `n4m:<method_id>` -> role -> usage of the generic procedures that bind a
/// Methods reference role, for a controller manifest's
/// `terminal_procedure_roles`.
#[pyfunction]
fn n4m_terminal_procedure_role_refs_json(manifest_json: &str) -> PyResult<String> {
    let refs = nirs4all::methods::n4m_terminal_procedure_role_refs(manifest_json)
        .map_err(py_core_error)?;
    serde_json::to_string(&refs).map_err(py_serde_error)
}

fn py_serde_error(error: serde_json::Error) -> PyErr {
    py_core_error(CoreDagMlError::Serialization(error))
}

fn py_core_error(error: CoreDagMlError) -> PyErr {
    Python::attach(|py| {
        let descriptor = error.descriptor();
        let instance: PyResult<Bound<'_, PyAny>> = (|| {
            let exc_type =
                py.import("dag_ml._dag_ml")?
                    .getattr(match descriptor.category.as_str() {
                        "validation" => "DagMlValidationError",
                        "runtime" => "DagMlRuntimeError",
                        "data" => "DagMlDataError",
                        "controller" => "DagMlControllerError",
                        "bundle" => "DagMlBundleError",
                        "lineage" => "DagMlLineageError",
                        "replay" => "DagMlReplayError",
                        "security" => "DagMlSecurityError",
                        "compatibility" => "DagMlCompatibilityError",
                        "internal" => "DagMlInternalError",
                        _ => "DagMlError",
                    })?;
            let instance = exc_type.call1((descriptor.message.clone(),))?;
            instance.setattr("category", descriptor.category.as_str())?;
            instance.setattr("code", descriptor.code.as_str())?;
            instance.setattr("severity", descriptor.severity.as_str())?;
            instance.setattr("remediation_hint", descriptor.remediation_hint.as_str())?;

            let context_json =
                serde_json::to_string(&descriptor.context).unwrap_or_else(|_| "{}".to_string());
            let descriptor_json =
                serde_json::to_string(&descriptor).unwrap_or_else(|_| descriptor.message.clone());
            let context = py.import("json")?.call_method1("loads", (&context_json,))?;
            instance.setattr("context", context)?;
            instance.setattr("context_json", context_json)?;
            instance.setattr("descriptor_json", descriptor_json)?;
            Ok(instance)
        })();

        match instance {
            Ok(instance) => PyErr::from_value(instance),
            Err(_) => pyo3::exceptions::PyRuntimeError::new_err(error.to_string()),
        }
    })
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(run_numerical_procedure_json, module)?)?;
    module.add_function(wrap_pyfunction!(recipe_source, module)?)?;
    module.add_function(wrap_pyfunction!(is_recipe_list, module)?)?;
    module.add_function(wrap_pyfunction!(run_pipeline_json, module)?)?;
    module.add_function(wrap_pyfunction!(dataset_operands, module)?)?;
    module.add_class::<ResultsReader>()?;
    let unsupported = module.py().get_type::<crate::host::UnsupportedRecipe>();
    module.add("UnsupportedRecipe", unsupported)?;
    module.add_function(wrap_pyfunction!(predict_pipeline_json, module)?)?;
    module.add_function(wrap_pyfunction!(explain_pipeline_json, module)?)?;
    module.add_function(wrap_pyfunction!(transform_pipeline_json, module)?)?;
    module.add_function(wrap_pyfunction!(run_procedure_json, module)?)?;
    module.add_function(wrap_pyfunction!(generated_sample_ids_json, module)?)?;
    module.add_function(wrap_pyfunction!(
        methods_pls_role_pipeline_contract_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        inspect_methods_role_pipeline_params_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(n4m_host_controller_specs_json, module)?)?;
    module.add_function(wrap_pyfunction!(n4m_terminal_procedure_refs_json, module)?)?;
    module.add_function(wrap_pyfunction!(
        n4m_terminal_procedure_role_refs_json,
        module
    )?)?;
    Ok(())
}

/// Keep the explicit absolute-path requirement of the native binding, while
/// sharing Core's immutable runtime image with archive and workflow calls.
fn runtime_from_source(
    path: &std::path::Path,
) -> Result<nirs4all::methods::MethodsRuntime, CoreDagMlError> {
    if !path.is_absolute() {
        return Err(CoreDagMlError::RuntimeValidation(
            "libn4m path must be absolute".into(),
        ));
    }
    nirs4all::methods::configure_methods_runtime_for_source(path)
        .map_err(|error| CoreDagMlError::RuntimeValidation(error.to_string()))
}

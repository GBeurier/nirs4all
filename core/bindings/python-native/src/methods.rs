//! Recipe execution, Methods procedures and operator descriptions.
use dag_ml_core::{DagMlError as CoreDagMlError, SampleId};
use pyo3::prelude::*;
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
pub(crate) fn parse_strict_value(json: &str, label: &str) -> PyResult<serde_json::Value> {
    dag_ml_core::canonical::parse_typed_json(json).map_err(|error| {
        let refusal = format!("{label} is not a strict TCV1 JSON document: {error}");
        py_core_error(dag_ml_core::DagMlError::CampaignValidation(refusal))
    })?;
    serde_json::from_str(json).map_err(py_serde_error)
}

pub(crate) fn serialize_json<T: Serialize>(value: &T) -> PyResult<String> {
    serde_json::to_string(value).map_err(py_serde_error)
}

/// Write each matrix of the caller where the request names it.
pub(crate) fn fill_matrices(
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
    // The dataset that calibrates a model before its robustness.
    if let Some(calibration) = request.get_mut("calibration") {
        fill_matrices(py, calibration, matrices)?;
    }
    let records = request.as_object_mut().into_iter();
    let records = records.flat_map(|item| item.iter_mut());
    let records = records.filter(|(name, _)| {
        let rows = [
            "dataset",
            "score_data",
            "calibration_data",
            "test_data",
            "training",
        ];
        rows.contains(&name.as_str())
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
    let source =
        nirs4all::decode_definition(text).map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(pythonize::pythonize(py, &source)?)
}

/// A list of steps or of recipes. Only the keys of Python objects are needed.
#[pyfunction]
fn is_recipe_list(items: &Bound<'_, PyAny>) -> PyResult<bool> {
    let items: Vec<Value> = pythonize::depythonize(items)?;
    Ok(nirs4all::runs::is_recipe_list(&items))
}

/// Merge the inputs of a Python dataset with the domains that IO read.
#[pyfunction]
fn dataset_operands(current: &str, given: &str) -> PyResult<String> {
    let mut item = serde_json::json!({"operands": parse_strict_value(current, "operands")?});
    nirs4all::dataset_read::add_operands(&mut item, parse_strict_value(given, "operands")?)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    serialize_json(&item["operands"])
}

#[pyfunction]
fn explanation_figures<'py>(
    py: Python<'py>,
    engine: &str,
    method: &str,
    names: Vec<String>,
    layout: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut options = pythonize::depythonize(layout)?;
    let layouts = nirs4all::charts::explanation_figures(engine, method, &names, &mut options)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(pythonize::pythonize(py, &layouts)?)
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
fn dataset_signal_json(
    py: Python<'_>,
    info: &str,
    matrix: &[u8],
    library: &str,
) -> PyResult<String> {
    let info = parse_strict_value(info, "signal detector")?;
    runtime_from_source(library.as_ref()).map_err(py_core_error)?;
    let result = py
        .detach(|| nirs4all::dataset_read::dataset_signal(&info, matrix))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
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
    let node = dag_ml_core::NodeId::new(node_id).map_err(py_core_error)?;
    serialize_json(
        &dag_ml_core::runtime::generated_sample_ids(&node, &parents, mixing.as_deref())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?,
    )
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
    module.add_function(wrap_pyfunction!(dataset_operands, module)?)?;
    let unsupported = module.py().get_type::<crate::host::UnsupportedRecipe>();
    module.add("UnsupportedRecipe", unsupported)?;
    module.add_function(wrap_pyfunction!(explanation_figures, module)?)?;
    module.add_function(wrap_pyfunction!(dataset_signal_json, module)?)?;
    module.add_function(wrap_pyfunction!(run_procedure_json, module)?)?;
    module.add_function(wrap_pyfunction!(generated_sample_ids_json, module)?)?;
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

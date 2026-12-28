//! The recipe generators of DAG-ML for `nirs4all_core.generator`.

use nirs4all::generation;
use pyo3::{exceptions::PyValueError, prelude::*};

/// The variants of one template, compiled once and read page by page.
#[pyclass(frozen)]
struct RecipeExpansion(generation::RecipeExpansion);

#[pymethods]
impl RecipeExpansion {
    #[new]
    fn new(request: &str) -> PyResult<Self> {
        generation::RecipeExpansion::new(request)
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    #[getter]
    fn total_count(&self) -> usize {
        self.0.total_count()
    }

    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.0.warnings().to_vec()
    }

    fn page_json(&self, start: usize, stop: usize) -> PyResult<String> {
        self.0
            .page_json(start, Some(stop))
            .map_err(PyValueError::new_err)
    }
}

#[pyfunction]
fn reads_predictions(merge: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(dag_ml_core::reads_predictions(&pythonize::depythonize(
        merge,
    )?))
}

#[pyfunction]
fn stack_merge<'py>(
    py: Python<'py>,
    previous: &Bound<'py, PyAny>,
    after_branch: bool,
    all_branches: bool,
    entry: &Bound<'py, PyAny>,
    aggregation: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    let result = dag_ml_core::stack_merge(
        pythonize::depythonize(previous)?,
        after_branch,
        all_branches,
        pythonize::depythonize(entry)?,
        aggregation,
    )
    .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(pythonize::pythonize(py, &result)?)
}

#[pyfunction]
fn count_recipe(template: &str, recipe: bool) -> PyResult<usize> {
    generation::count_recipe(template, recipe).map_err(PyValueError::new_err)
}

#[pyfunction]
fn resolve_presets_json(template: &str, presets: &str) -> PyResult<String> {
    generation::resolve_presets_json(template, presets).map_err(PyValueError::new_err)
}

#[pyfunction]
fn capability_manifest(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    Ok(pythonize::pythonize(py, &nirs4all::capability_manifest())?)
}

#[pyfunction]
fn recipe_keywords_json() -> PyResult<String> {
    generation::recipe_keywords_json().map_err(PyValueError::new_err)
}

#[pyfunction]
fn pipeline_document(input: &str) -> PyResult<String> {
    let document = nirs4all::pipeline_document(input).map_err(PyValueError::new_err)?;
    serde_json::to_string(&document).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn portable_class_names(input: &str) -> PyResult<Vec<String>> {
    let value = serde_json::from_str(input).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(nirs4all::portable_class_names(&value))
}

#[pyfunction]
fn template_arguments<'py>(
    py: Python<'py>,
    fields: std::collections::BTreeMap<String, (bool, bool, bool)>,
) -> PyResult<Bound<'py, PyAny>> {
    let args = dag_ml_core::generation::template::template_arguments(&fields)
        .map_err(PyValueError::new_err)?;
    Ok(pythonize::pythonize(py, &args)?)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(pipeline_document, module)?)?;
    module.add_function(wrap_pyfunction!(portable_class_names, module)?)?;
    module.add_function(wrap_pyfunction!(template_arguments, module)?)?;
    module.add_class::<RecipeExpansion>()?;
    module.add_function(wrap_pyfunction!(reads_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(stack_merge, module)?)?;
    module.add_function(wrap_pyfunction!(count_recipe, module)?)?;
    module.add_function(wrap_pyfunction!(resolve_presets_json, module)?)?;
    module.add_function(wrap_pyfunction!(capability_manifest, module)?)?;
    module.add_function(wrap_pyfunction!(recipe_keywords_json, module)?)
}

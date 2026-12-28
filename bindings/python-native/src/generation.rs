//! The recipe generators of DAG-ML for Python.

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

type Steps<'py> = Vec<Bound<'py, PyAny>>;

#[pyfunction]
fn choice_steps<'py>(
    py: Python<'py>,
    before: Steps<'py>,
    choices: Vec<Steps<'py>>,
) -> PyResult<(Steps<'py>, Steps<'py>)> {
    let (before, choices) = generation::choice_steps::<_, PyErr>(
        before,
        choices,
        |a, b| a.is(b),
        |step| {
            if step.cast::<pyo3::types::PyMapping>().is_ok() {
                Ok(pythonize::depythonize(
                    &step.call_method1("get", ("merge",))?,
                )?)
            } else {
                Ok(serde_json::Value::Null)
            }
        },
    )?;
    // One step stays a step: the mean of the branches cannot stand in a list.
    let written = |mut steps: Steps<'py>| match steps.len() {
        1 => Ok(steps.remove(0)),
        _ => Ok(pyo3::types::PyList::new(py, steps)?.into_any()),
    };
    let choices = choices.into_iter().map(written);
    Ok((before, choices.collect::<PyResult<_>>()?))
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
fn capability_manifest(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    Ok(pythonize::pythonize(py, &nirs4all::capability_manifest())?)
}

#[pyfunction]
fn recipe_keywords_json() -> PyResult<String> {
    generation::recipe_keywords_json().map_err(PyValueError::new_err)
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
    module.add_function(wrap_pyfunction!(template_arguments, module)?)?;
    module.add_class::<RecipeExpansion>()?;
    module.add_function(wrap_pyfunction!(choice_steps, module)?)?;
    module.add_function(wrap_pyfunction!(stack_merge, module)?)?;
    module.add_function(wrap_pyfunction!(capability_manifest, module)?)?;
    module.add_function(wrap_pyfunction!(recipe_keywords_json, module)?)
}

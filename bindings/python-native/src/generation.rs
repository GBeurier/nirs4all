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
fn count_recipe(template: &str, recipe: bool) -> PyResult<usize> {
    generation::count_recipe(template, recipe).map_err(PyValueError::new_err)
}

#[pyfunction]
fn resolve_presets_json(template: &str, presets: &str) -> PyResult<String> {
    generation::resolve_presets_json(template, presets).map_err(PyValueError::new_err)
}

#[pyfunction]
fn recipe_warnings(template: &str) -> PyResult<Vec<String>> {
    generation::recipe_warnings(template).map_err(PyValueError::new_err)
}

#[pyfunction]
fn recipe_keywords_json() -> PyResult<String> {
    generation::recipe_keywords_json().map_err(PyValueError::new_err)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RecipeExpansion>()?;
    module.add_function(wrap_pyfunction!(count_recipe, module)?)?;
    module.add_function(wrap_pyfunction!(resolve_presets_json, module)?)?;
    module.add_function(wrap_pyfunction!(recipe_warnings, module)?)?;
    module.add_function(wrap_pyfunction!(recipe_keywords_json, module)?)
}

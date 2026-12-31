//! Export a fitted linear model in the Core ONNX profile.

use nirs4all::n4a_onnx_linear as linear;
use pyo3::{prelude::*, types::PyBytes};

fn refused(error: impl std::fmt::Display) -> PyErr {
    super::n4a_error("ONNX linear export", error)
}

#[pyfunction]
fn write_onnx_linear<'py>(
    py: Python<'py>,
    graph: &[u8],
    axes_json: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let axes = serde_json::from_str(axes_json).map_err(refused)?;
    let bytes = linear::write(graph, axes).map_err(refused)?;
    Ok(PyBytes::new(py, &bytes))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(write_onnx_linear, module)?)
}

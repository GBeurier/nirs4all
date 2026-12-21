//! Python buffer views for the shared Core ONNX linear profile.

use nirs4all::n4a_onnx_linear as linear;
use pyo3::{buffer::PyBuffer, prelude::*, types::PyBytes};

fn refused(error: impl std::fmt::Display) -> PyErr {
    super::n4a_error("ONNX linear prediction", error)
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

#[pyfunction]
fn inspect_onnx_linear(archive: &[u8]) -> PyResult<String> {
    let info = linear::inspect(archive).map_err(refused)?;
    serde_json::to_string(&info).map_err(refused)
}

fn matrix<'a>(
    buffer: &'a PyBuffer<f32>,
    py: Python<'a>,
    shape: [usize; 2],
) -> PyResult<impl ExactSizeIterator<Item = f32> + 'a> {
    if buffer.shape() != shape {
        return Err(refused("buffer dimensions differ from the request"));
    }
    let cells = buffer
        .as_slice(py)
        .ok_or_else(|| refused("expected a C-contiguous float32 matrix"))?;
    Ok(cells.iter().map(|value| value.get()))
}

#[pyfunction]
fn prepare_onnx_linear(
    archive: &[u8],
    request_json: &str,
    values: &Bound<'_, PyAny>,
) -> PyResult<LinearPlan> {
    let request: linear::Request = serde_json::from_str(request_json).map_err(refused)?;
    let buffer = PyBuffer::<f32>::get(values)?;
    let cells = matrix(&buffer, values.py(), request.shape)?;
    linear::prepare(archive, request, cells)
        .map(LinearPlan)
        .map_err(refused)
}

#[pyclass(frozen, module = "nirs4all_core._native")]
struct LinearPlan(linear::Plan);

#[pymethods]
impl LinearPlan {
    fn info(&self) -> PyResult<String> {
        serde_json::to_string(self.0.info()).map_err(refused)
    }

    fn model<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.0.model())
    }

    fn seal(
        &self,
        output_name: &str,
        shape_json: &str,
        values: &Bound<'_, PyAny>,
    ) -> PyResult<String> {
        let shape = serde_json::from_str(shape_json).map_err(refused)?;
        let buffer = PyBuffer::<f32>::get(values)?;
        let cells = matrix(&buffer, values.py(), shape)?;
        let receipt = self.0.seal(output_name, shape, cells).map_err(refused)?;
        serde_json::to_string(&receipt).map_err(refused)
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(write_onnx_linear, module)?)?;
    module.add_function(wrap_pyfunction!(inspect_onnx_linear, module)?)?;
    module.add_function(wrap_pyfunction!(prepare_onnx_linear, module)?)?;
    Ok(())
}

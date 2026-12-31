//! Keep admission and the model snapshot together across an ONNX Runtime call.
use nirs4all::n4a_onnx_neural as neural;
use pyo3::{
    buffer::{Element, PyBuffer},
    prelude::*,
    types::PyBytes,
};

fn refused(error: impl std::fmt::Display) -> PyErr {
    super::n4a_error("ONNX neural pipeline", error)
}

#[pyfunction]
fn write_onnx_neural<'py>(
    py: Python<'py>,
    graph: &[u8],
    axes_json: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let axes = serde_json::from_str(axes_json).map_err(refused)?;
    let bytes = neural::write(graph, axes).map_err(refused)?;
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction]
fn inspect_onnx_neural<'py>(py: Python<'py>, archive: &[u8]) -> PyResult<Bound<'py, PyAny>> {
    pythonize::pythonize(py, &neural::inspect(archive).map_err(refused)?).map_err(refused)
}

#[pyclass(frozen, module = "nirs4all_core._native")]
struct NeuralPlan(neural::Plan);

fn matrix<'a, T: Element + 'a>(
    py: Python<'a>,
    values: &'a PyBuffer<T>,
) -> PyResult<impl ExactSizeIterator<Item = T> + 'a> {
    let slice = values
        .as_slice(py)
        .ok_or_else(|| refused("expected contiguous matrix values"))?;
    Ok(slice.iter().map(|value| value.get()))
}

#[pyfunction]
fn prepare_onnx_neural(
    py: Python<'_>,
    archive: &[u8],
    request_json: &str,
    values: PyBuffer<f64>,
) -> PyResult<NeuralPlan> {
    let request: neural::Request = serde_json::from_str(request_json).map_err(refused)?;
    if values.shape() != request.shape {
        return Err(refused("input dimensions differ from request"));
    }
    let plan = neural::prepare(archive, request, matrix(py, &values)?).map_err(refused)?;
    Ok(NeuralPlan(plan))
}

#[pymethods]
impl NeuralPlan {
    #[getter]
    fn model<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.0.model())
    }

    #[getter]
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        pythonize::pythonize(py, self.0.info()).map_err(refused)
    }

    fn seal<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        values: PyBuffer<f32>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let shape = values
            .shape()
            .try_into()
            .map_err(|_| refused("expected a rank-two output"))?;
        let receipt = self
            .0
            .seal(name, shape, matrix(py, &values)?)
            .map_err(refused)?;
        pythonize::pythonize(py, &receipt).map_err(refused)
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(write_onnx_neural, module)?)?;
    module.add_function(wrap_pyfunction!(inspect_onnx_neural, module)?)?;
    module.add_function(wrap_pyfunction!(prepare_onnx_neural, module)?)
}

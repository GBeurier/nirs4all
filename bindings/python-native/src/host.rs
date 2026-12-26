//! The Python carrier of a Core host: each frame is one call of a Python object, and its
//! answer is the pair of the JSON fields and the block.
use std::sync::Arc;

use dag_ml_core::NumericMatrix;
use nirs4all::methods::host::{with_hosts, Host, HostAnswer, HostCall, HostError};
use nirs4all::runs::RunError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes};

pyo3::create_exception!(
    nirs4all_core,
    UnsupportedRecipe,
    pyo3::exceptions::PyValueError,
    "The recipe is well formed, and this version of Core does not run it yet."
);

struct PythonHost {
    language: String,
    object: Py<PyAny>,
}

/// A writable buffer of binary64. It is one copy, because a fitted model may keep its rows
/// longer than the call (`KNeighborsRegressor` does).
pub(crate) fn number_buffer<'py>(
    py: Python<'py>,
    values: &[f64],
) -> PyResult<Bound<'py, PyByteArray>> {
    PyByteArray::new_with(py, size_of_val(values), |out| {
        for (slot, value) in out.chunks_exact_mut(8).zip(values) {
            slot.copy_from_slice(&value.to_ne_bytes());
        }
        Ok(())
    })
}

impl PythonHost {
    fn frame(&self, py: Python<'_>, call: &HostCall<'_>, fields: &str) -> PyResult<HostFrame> {
        let block = |matrix: Option<&NumericMatrix>| {
            let matrix = matrix.map(|matrix| number_buffer(py, &matrix.values));
            matrix.transpose()
        };
        let state = call.state.map(|state| PyBytes::new(py, state));
        let blocks = (fields, block(call.rows.x)?, block(call.rows.y)?, state);
        self.object.bind(py).call1(blocks)?.extract()
    }
}

type HostFrame = (String, Option<Vec<u8>>);

impl Host for PythonHost {
    fn language(&self) -> &str {
        &self.language
    }

    fn call(&self, call: &HostCall<'_>) -> Result<HostAnswer, HostError> {
        let failed = |message: String| HostError {
            message,
            refused: false,
        };
        let fields = serde_json::to_string(call).map_err(|error| failed(error.to_string()))?;
        let answer = Python::attach(|py| {
            self.frame(py, call, &fields).map_err(|error| {
                use pyo3::exceptions::{PyArithmeticError, PyValueError};
                // As a status of Methods: these rows or parameters, not the machine.
                let refused = error.is_instance_of::<PyValueError>(py)
                    || error.is_instance_of::<PyArithmeticError>(py);
                HostError {
                    message: error.to_string(),
                    refused,
                }
            })
        })?;
        HostAnswer::from_frame(&answer.0, answer.1.as_deref().unwrap_or_default())
    }
}

/// Run `workflow` without the GIL, with these hosts. The first one is the caller's.
pub(crate) fn run_with<T: Send>(
    py: Python<'_>,
    hosts: Vec<Bound<'_, PyAny>>,
    workflow: impl FnOnce() -> Result<T, RunError> + Send,
) -> PyResult<T> {
    attempt(py, hosts, workflow)?.map_err(|error| match error.unsupported {
        true => UnsupportedRecipe::new_err(error.message),
        false => pyo3::exceptions::PyValueError::new_err(error.message),
    })
}

/// As `run_with`, with the failure for the caller.
pub(crate) fn attempt<T: Send, E: Send>(
    py: Python<'_>,
    hosts: Vec<Bound<'_, PyAny>>,
    workflow: impl FnOnce() -> Result<T, E> + Send,
) -> PyResult<Result<T, E>> {
    let hosts = hosts
        .into_iter()
        .map(|object| {
            Ok::<_, PyErr>(Arc::new(PythonHost {
                language: object.getattr("language")?.extract()?,
                object: object.unbind(),
            }) as Arc<dyn Host>)
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(py.detach(|| with_hosts(hosts, workflow)))
}

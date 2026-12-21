//! Publish directly from a Python buffer and map the verified file into an
//! independent Python buffer export. The coordinator retains the original fd.

use std::os::fd::{AsRawFd, IntoRawFd};

use nirs4all::sealed_signal::{publish, VerifiedSignal};
use pyo3::{buffer::PyBuffer, exceptions::PyValueError, prelude::*, types::PyTuple};

#[pyfunction]
fn publish_sealed_signal<'py>(
    buffer: &Bound<'py, PyAny>,
    source_id: &str,
    sample_ids: Vec<String>,
    wavelengths: Vec<f64>,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = buffer.py();
    let data = PyBuffer::<u8>::get(buffer)?;
    if !data.is_c_contiguous() {
        return Err(PyValueError::new_err("Expected a contiguous byte buffer"));
    }
    let (file, descriptor) = publish(source_id, &sample_ids, &wavelengths, |target| {
        data.copy_to_slice(py, target).map_err(|e| e.to_string())
    })
    .map_err(PyValueError::new_err)?;
    let result = (file.as_raw_fd(), descriptor).into_pyobject(py)?;
    // The context manager takes ownership only after Python has its result.
    let _ = file.into_raw_fd();
    Ok(result)
}

#[pyfunction]
fn open_sealed_signal<'py>(
    py: Python<'py>,
    descriptor: &str,
    source_id: &str,
    sample_ids: Vec<String>,
    wavelengths: Vec<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let signal = VerifiedSignal::open(descriptor, &sample_ids).map_err(PyValueError::new_err)?;
    if signal.manifest().tensor_id != source_id || signal.wavelengths() != wavelengths {
        return Err(PyValueError::new_err(
            "Sealed signal source or wavelengths changed",
        ));
    }
    let mmap = py.import("mmap")?;
    // Use the independently pinned file, never the number in the descriptor.
    // The Python mmap survives both the verification mapping and its fd.
    mmap.getattr("mmap")?.call1((
        signal.file().as_raw_fd(),
        signal.manifest().data_bytes,
        mmap.getattr("MAP_PRIVATE")?,
        mmap.getattr("PROT_READ")?,
    ))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(publish_sealed_signal, module)?)?;
    module.add_function(wrap_pyfunction!(open_sealed_signal, module)?)?;
    Ok(())
}

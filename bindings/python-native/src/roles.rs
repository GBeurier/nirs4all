//! Keep the fitted Python Methods object for its NumPy and sklearn interfaces.
use nirs4all::RoleEnvelope;
use pyo3::{exceptions::PyValueError, prelude::*, pybacked::PyBackedBytes, types::PyBytes};
use pythonize::{depythonize, pythonize};

#[pyfunction]
fn role_capabilities<'py>(
    py: Python<'py>,
    manifest: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(pythonize(
        py,
        &nirs4all::manifest_role_capabilities(&depythonize(manifest)?)
            .map_err(PyValueError::new_err)?,
    )?)
}

#[pyfunction]
fn role_steps(recipe: &Bound<'_, PyAny>) -> PyResult<()> {
    nirs4all::role_steps(&depythonize(recipe)?)
        .map(drop)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn role_inputs<'py>(
    py: Python<'py>,
    rows: usize,
    width: usize,
    ids: Option<Vec<String>>,
    inputs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let inputs = nirs4all::role_inputs(rows, width, ids.as_deref(), depythonize(inputs)?)
        .map_err(PyValueError::new_err)?;
    Ok(pythonize(py, &inputs)?)
}

#[pyfunction]
fn read_role_pipeline<'py>(
    py: Python<'py>,
    text: &str,
    restore: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let envelope = RoleEnvelope::read(text).map_err(PyValueError::new_err)?;
    let steps = nirs4all::role_steps(&envelope.recipe).map_err(PyValueError::new_err)?;
    let states = envelope
        .payloads
        .iter()
        .map(|bytes| PyBytes::new(py, bytes))
        .collect::<Vec<_>>();
    let pipeline = restore.call1((
        pythonize(py, steps)?,
        states,
        envelope.feature_names.as_ref(),
        pythonize(py, &envelope.class_names)?,
    ))?;
    let mut fitted = Vec::new();
    for step in pipeline.getattr("steps_info_")?.try_iter()? {
        let step = step?;
        if step.get_item("state_index")?.extract::<i32>()? >= 0 {
            fitted.push((
                step.get_item("method_id")?.extract::<String>()?,
                step.get_item("contains_training_rows")?.extract::<bool>()?,
            ));
        }
    }
    envelope
        .check(
            pipeline.getattr("n_features_in_")?.extract()?,
            fitted.iter().map(|(name, flag)| (name.as_str(), *flag)),
        )
        .map_err(PyValueError::new_err)?;
    Ok((pythonize(py, &envelope.recipe)?, pipeline))
}

#[pyfunction]
fn role_document<'py>(
    py: Python<'py>,
    recipe: &Bound<'py, PyAny>,
    width: usize,
    names: Option<Vec<String>>,
    states: Vec<(String, PyBackedBytes, bool)>,
    labels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let states = states
        .iter()
        .map(|(name, data, flag)| (name.as_str(), data.as_ref(), *flag));
    let mut document = RoleEnvelope::write(
        &depythonize(recipe)?,
        width,
        names.as_deref(),
        states,
        depythonize(labels)?,
    );
    // Python writes the column names before the states.
    if let Some(fields) = document.as_object_mut() {
        if let Some(states) = fields.shift_remove("states") {
            fields.insert("states".into(), states);
        }
    }
    Ok(pythonize(py, &document)?)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("N4M_ROLE_PREFIX", nirs4all::N4M_ROLE_PREFIX)?;
    module.add(
        "N4M_TRAINED_PIPELINE_SCHEMA",
        nirs4all::N4M_TRAINED_PIPELINE_SCHEMA,
    )?;
    module.add_function(wrap_pyfunction!(role_capabilities, module)?)?;
    module.add_function(wrap_pyfunction!(role_steps, module)?)?;
    module.add_function(wrap_pyfunction!(role_inputs, module)?)?;
    module.add_function(wrap_pyfunction!(read_role_pipeline, module)?)?;
    module.add_function(wrap_pyfunction!(role_document, module)?)
}

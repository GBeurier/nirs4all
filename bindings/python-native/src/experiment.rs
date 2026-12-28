//! Paths, optional Python arguments and detached dictionaries for a checked experiment.
use nirs4all::results::{open_experiment_results, save_experiment_results, ExperimentResults};
use pyo3::{
    exceptions::{PyFileExistsError, PyKeyError, PyValueError},
    prelude::*,
};
use pythonize::{depythonize, pythonize};
use std::path::PathBuf;

#[pyclass(frozen)]
pub(crate) struct Experiment(ExperimentResults);

#[pymethods]
impl Experiment {
    #[staticmethod]
    fn open(path: PathBuf) -> PyResult<Self> {
        open_experiment_results(path)
            .map(Self)
            .map_err(PyValueError::new_err)
    }
    #[staticmethod]
    fn save(
        source: PathBuf,
        path: PathBuf,
        run: &str,
        winner: &str,
        model: Option<PathBuf>,
    ) -> PyResult<Self> {
        save_experiment_results(source, path, model.as_deref(), Some((run, winner)))
            .map(Self)
            .map_err(|e| {
                if e == "experiment destination already exists" {
                    PyFileExistsError::new_err(e)
                } else {
                    PyValueError::new_err(e)
                }
            })
    }
    #[staticmethod]
    fn from_workspace(path: PathBuf, run: String, view: &Bound<'_, PyAny>) -> PyResult<Self> {
        ExperimentResults::from_workspace(path, run, &depythonize(view)?)
            .map(Self)
            .map_err(PyValueError::new_err)
    }
    #[getter]
    fn index<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(pythonize(py, &self.0.index)?)
    }
    #[getter]
    fn view<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(pythonize(py, &self.0.native)?)
    }
    #[getter]
    fn model_archive(&self) -> Option<PathBuf> {
        self.0.model_archive.clone()
    }
    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(pythonize(py, &self.0.summary())?)
    }
    fn compare<'py>(
        &self,
        py: Python<'py>,
        variant: Option<&str>,
        partition: Option<&str>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Ok(pythonize(
            py,
            &self
                .0
                .scores(variant, partition)
                .map_err(PyKeyError::new_err)?,
        )?)
    }
    fn predictions<'py>(
        &self,
        py: Python<'py>,
        arrays: bool,
        variant: Option<&str>,
        partition: Option<&str>,
        fold: Option<&str>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Ok(pythonize(
            py,
            &self
                .0
                .rows(variant, partition, fold, arrays)
                .map_err(PyKeyError::new_err)?,
        )?)
    }
}

//! The Python carrier of a Core host: each frame is one call of a Python object, and its
//! answer is the pair of the JSON fields and the block.
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use dag_ml_core::{NumericMatrix, StateBytes};
use nirs4all::methods::host::{with_hosts, Host, HostAnswer, HostCall, HostError};
use nirs4all::methods::host_process::HostProgram;
use nirs4all::runs::{watch, RunError, RunEvent, RunWatcher};
use pyo3::exceptions::{PyException, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::sync::PyOnceLock;
use pyo3::types::{IntoPyDict, PyByteArray, PyBytes, PyDict, PyType};

pyo3::create_exception!(
    nirs4all_core,
    UnsupportedRecipe,
    PyValueError,
    "The recipe is well formed, and this version of Core does not run it yet."
);

/// What the operators of a run raised, for its caller.
#[derive(Clone, Default)]
struct Raised {
    /// The first stop: a `KeyboardInterrupt`, a `SystemExit`, or an error of `progress`.
    stop: Arc<Mutex<Option<PyErr>>>,
    /// The last error of an operator, with the line that raised it.
    failure: Arc<Mutex<Option<PyErr>>>,
}

fn locked(slot: &Mutex<Option<PyErr>>) -> MutexGuard<'_, Option<PyErr>> {
    slot.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Raised {
    /// Keep the error of an operator. As in Python, a stop is an exception that is no `Exception`.
    fn keep(&self, py: Python<'_>, error: PyErr) {
        match error.is_instance_of::<PyException>(py) {
            true => *locked(&self.failure) = Some(error),
            false => self.stop(error),
        }
    }

    fn stop(&self, error: PyErr) {
        locked(&self.stop).get_or_insert(error);
    }

    /// The failure of a run for its caller, with the error of its operator as the cause.
    fn outcome<T>(&self, py: Python<'_>, done: Result<T, RunError>) -> PyResult<T> {
        done.map_err(|error| {
            let cause = locked(&self.failure).take();
            let cause = cause.filter(|cause| error.message.contains(&cause.to_string()));
            let error = match error.unsupported {
                true => UnsupportedRecipe::new_err(error.message),
                false => PyValueError::new_err(error.message),
            };
            error.set_cause(py, cause);
            error
        })
    }
}

struct PythonHost {
    language: String,
    object: Py<PyAny>,
    raised: Raised,
    /// This interpreter and its version, for a host that computes here.
    program: Option<(PathBuf, String)>,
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
    /// A `HostProgram` of Python names the program of another language, which Core starts.
    fn of(object: Bound<'_, PyAny>, raised: Raised) -> PyResult<Arc<dyn Host>> {
        let language: String = object.getattr("language")?.extract()?;
        if let Some(program) = object.getattr_opt("program")? {
            return Ok(Arc::new(HostProgram::new(
                language,
                program.extract::<PathBuf>()?,
            )));
        }
        let python = object.py().version_info();
        let python = format!("Python {}.{}.{}", python.major, python.minor, python.patch);
        let path = object.py().import("sys")?.getattr("executable")?;
        let path = path.extract::<Option<PathBuf>>()?.unwrap_or_default();
        Ok(Arc::new(Self {
            program: (language == "python").then_some((path, python)),
            language,
            object: object.unbind(),
            raised,
        }))
    }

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

type HostFrame = (String, Option<PyBackedBytes>);

/// The JSON of an answer, and the fitted states that its records name, by their SHA-256.
pub(crate) type Answer<'py> = (String, Bound<'py, PyDict>);

/// The answer of `run`. `states` are the fitted states of the records in its request.
pub(crate) fn beside<'py>(
    py: Python<'py>,
    states: Vec<PyBackedBytes>,
    run: impl FnOnce() -> PyResult<String>,
) -> PyResult<Answer<'py>> {
    let states = states.into_iter().map(StateBytes::from_owner).collect();
    let (answer, made) = nirs4all::run_states::beside(states, run);
    let states = PyDict::new(py);
    for (sha256, state) in made {
        states.set_item(sha256, PyBytes::new(py, &state))?;
    }
    Ok((answer?, states))
}

/// Whether an estimator raised `optuna.TrialPruned`.
fn prunes(py: Python<'_>, error: &PyErr) -> PyResult<bool> {
    let modules = py.import("sys")?.getattr("modules")?;
    let optuna = modules.call_method1("get", ("optuna",))?;
    if optuna.is_none() {
        return Ok(false);
    }
    error.value(py).is_instance(&optuna.getattr("TrialPruned")?)
}

impl Host for PythonHost {
    fn language(&self) -> &str {
        &self.language
    }

    fn call(&self, call: &HostCall<'_>) -> Result<HostAnswer, HostError> {
        let failed = |message: String| HostError {
            message,
            refused: false,
            pruned: false,
        };
        let fields = serde_json::to_string(call).map_err(|error| failed(error.to_string()))?;
        let answer = Python::attach(|py| {
            self.frame(py, call, &fields).map_err(|error| {
                use pyo3::exceptions::{PyArithmeticError, PyRuntimeError};
                // As a status of Methods: these rows or parameters, not the machine. Torch and
                // many estimators have `RuntimeError` for them.
                let pruned = prunes(py, &error).unwrap_or(false);
                let refused = pruned
                    || error.is_instance_of::<PyValueError>(py)
                    || error.is_instance_of::<PyRuntimeError>(py)
                    || error.is_instance_of::<PyArithmeticError>(py);
                let message = error.to_string();
                self.raised.keep(py, error);
                HostError {
                    message,
                    refused,
                    pruned,
                }
            })
        })?;
        let block = answer.1.map(StateBytes::from_owner);
        HostAnswer::from_frame(&answer.0, block.unwrap_or_else(|| Vec::new().into()))
    }

    fn program(&self) -> Option<(PathBuf, String)> {
        self.program.clone()
    }

    /// Python computes one call at a time, so each worker needs a host of its own.
    fn worker(&self) -> Result<Option<Arc<dyn Host>>, HostError> {
        let failed = |message: String| HostError {
            message,
            refused: false,
            pruned: false,
        };
        Python::attach(|py| {
            let object = self.object.bind(py);
            if !object.hasattr("worker")? {
                return Ok(None);
            }
            let worker = object.call_method0("worker")?;
            Self::of(worker, self.raised.clone()).map(Some)
        })
        .map_err(|error: PyErr| failed(error.to_string()))?
        .map(Some)
        .ok_or_else(|| {
            let language = &self.language;
            failed(format!(
                "the `{language}` host has no `worker` method: set `n_jobs` to 1"
            ))
        })
    }
}

/// Run `workflow` without the GIL, with these hosts. The first one is the caller's.
pub(crate) fn run_with<T: Send>(
    py: Python<'_>,
    hosts: Vec<Bound<'_, PyAny>>,
    workflow: impl FnOnce() -> Result<T, RunError> + Send,
) -> PyResult<T> {
    let raised = Raised::default();
    let done = attempt_with(py, hosts, &raised, workflow)?;
    raised.outcome(py, done)
}

/// As `run_with`, for a run that `progress` follows. An error of `progress`, a signal such as
/// Ctrl-C and a stop that an operator raises end the run, and the caller receives them. `trials` receives all the finished
/// trials of a search after each new one.
pub(crate) fn run_watched<T: Send>(
    py: Python<'_>,
    hosts: Vec<Bound<'_, PyAny>>,
    progress: Option<Py<PyAny>>,
    trials: Option<Py<PyAny>>,
    workflow: impl FnOnce() -> Result<T, RunError> + Send,
) -> PyResult<T> {
    let raised = Raised::default();
    let keep = |raised: &Raised, outcome: PyResult<()>| {
        if let Err(error) = outcome {
            raised.stop(error);
        }
    };
    let (told, tried, asked) = (raised.clone(), raised.clone(), raised.clone());
    let watcher = RunWatcher {
        on_task: Arc::new(move |event: &RunEvent<'_>| {
            let Some(progress) = &progress else {
                return;
            };
            let call = |py: Python<'_>| {
                let event = pythonize::pythonize(py, event)?;
                progress.bind(py).call1((event,)).map(drop)
            };
            keep(&told, Python::attach(call));
        }),
        on_trial: Arc::new(move |found| {
            let Some(trials) = &trials else {
                return;
            };
            let call = |py: Python<'_>| {
                let found = pythonize::pythonize(py, found)?;
                trials.bind(py).call1((found,)).map(drop)
            };
            keep(&tried, Python::attach(call));
        }),
        stop: Arc::new(move || {
            keep(&asked, Python::attach(|py| py.check_signals()));
            locked(&asked.stop).is_some()
        }),
    };
    let done = with(py, hosts, &raised, || watch(watcher, workflow))?;
    let stop = locked(&raised.stop).take();
    match (done, stop) {
        (Err(stopped), Some(error)) if stopped.stopped => {
            let note = error.value(py).call_method1("add_note", (stopped.message,));
            note.and(Err(error))
        }
        (_, Some(error)) => Err(error),
        (done, None) => raised.outcome(py, done),
    }
}

/// What a command refused: a `ValueError`, as from a run, and the `RuntimeError` of each command.
pub(crate) fn command_refused(py: Python<'_>, message: String) -> PyErr {
    static KIND: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    let kind = KIND.get_or_try_init(py, || {
        let bases = (
            py.get_type::<PyRuntimeError>(),
            py.get_type::<PyValueError>(),
        );
        let fields = [("__module__", "nirs4all_core")].into_py_dict(py)?;
        let kind = py.get_type::<PyType>();
        let kind = kind.call1(("CommandRefused", bases, fields))?;
        Ok(kind.cast_into::<PyType>()?.unbind())
    });
    match kind {
        Ok(kind) => PyErr::from_type(kind.bind(py).clone(), message),
        Err(error) => error,
    }
}

/// As `run_with`, with the failure for the caller.
pub(crate) fn attempt<T: Send, E: Send>(
    py: Python<'_>,
    hosts: Vec<Bound<'_, PyAny>>,
    workflow: impl FnOnce() -> Result<T, E> + Send,
) -> PyResult<Result<T, E>> {
    attempt_with(py, hosts, &Raised::default(), workflow)
}

/// The outcome of `workflow`, or the stop that one of its operators raised.
fn attempt_with<T: Send, E: Send>(
    py: Python<'_>,
    hosts: Vec<Bound<'_, PyAny>>,
    raised: &Raised,
    workflow: impl FnOnce() -> Result<T, E> + Send,
) -> PyResult<Result<T, E>> {
    let done = with(py, hosts, raised, workflow)?;
    locked(&raised.stop).take().map_or(Ok(done), Err)
}

fn with<T: Send, E: Send>(
    py: Python<'_>,
    hosts: Vec<Bound<'_, PyAny>>,
    raised: &Raised,
    workflow: impl FnOnce() -> Result<T, E> + Send,
) -> PyResult<Result<T, E>> {
    let hosts = hosts.into_iter();
    let hosts = hosts.map(|object| PythonHost::of(object, raised.clone()));
    let hosts = hosts.collect::<PyResult<Vec<_>>>()?;
    Ok(py.detach(|| with_hosts(hosts, workflow)))
}

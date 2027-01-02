//! Trained models in a file that Core reads itself, for a recipe of any language: a `.n4a`, and an
//! `.onnx` with ONNX Runtime. A recipe names the file as a step, and the run does not train it.
//!
//! The operator is `file:TrainedOperator`, with the parameters `file`, `name` and `sha256`. Its
//! state holds the bytes of the file, so an exported model does not need the first file.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use dag_ml_core::{runtime::NumericMatrix, StateBytes};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::host::{Host, HostAction, HostAnswer, HostCall, HostError, TRAINED_OPERATOR};
use crate::n4a::OwnedN4a;

pub(crate) const LANGUAGE: &str = "file";
/// The operator that reads each kind of file. Core reads the first two for every language, and the
/// program of a language reads the others.
const READERS: [(&str, &[&str]); 3] = [
    ("file:TrainedOperator", &["n4a", "onnx"]),
    ("r:nirs4all::TrainedOperator", &["rds"]),
    (
        "python:nirs4all.hosts.trained.TrainedOperator",
        &[
            "joblib", "pkl", "pickle", "h5", "hdf5", "keras", "pt", "pth", "ckpt",
        ],
    ),
];

/// The operator for a file with the name of a trained model.
pub(crate) fn reader(file: &str) -> Option<&'static str> {
    let end = Path::new(file).extension()?.to_str()?.to_lowercase();
    let mut readers = READERS.iter();
    let own = readers.find(|(_, ends)| ends.contains(&&*end));
    own.map(|(reader, _)| *reader)
}

/// The language that alone reads the model file `path`, for a person.
pub(crate) fn own_language(path: &Path) -> Option<&'static str> {
    match reader(&path.to_string_lossy())?.split_once(':')?.0 {
        "python" => Some("Python"),
        "r" => Some("R"),
        _ => None,
    }
}

fn refused(message: impl std::fmt::Display) -> HostError {
    HostError {
        message: message.to_string(),
        refused: true,
        pruned: false,
    }
}

/// What a model says of some rows.
pub(crate) struct Prediction {
    /// One column for each target. Empty for the classes of a classifier.
    pub(crate) values: Option<NumericMatrix>,
    /// The class of each row.
    pub(crate) labels: Option<Vec<String>>,
    /// One column for each class.
    pub(crate) scores: Option<NumericMatrix>,
    /// The names of these columns. None for a network, which does not name its outputs.
    pub(crate) classes: Option<Vec<String>>,
}

enum Model {
    Archive(Box<OwnedN4a>),
    #[cfg(feature = "onnx-runtime")]
    Onnx(Box<onnx::Graph>),
}

/// The bytes of a file, and the model in them.
pub(crate) struct ModelBytes {
    bytes: StateBytes,
    model: Model,
}

impl ModelBytes {
    pub(crate) fn open(bytes: Vec<u8>) -> Result<Self, String> {
        let model = match bytes.starts_with(b"PK") {
            true => {
                let archive = crate::n4a::open_owned_n4a_bytes(
                    bytes.clone().into_boxed_slice(),
                    crate::n4a::N4aMemoryBudget::host_allocator(),
                );
                Model::Archive(Box::new(archive.map_err(|error| error.to_string())?))
            }
            #[cfg(feature = "onnx-runtime")]
            false => Model::Onnx(Box::new(onnx::Graph::open(&bytes)?)),
            #[cfg(not(feature = "onnx-runtime"))]
            false => return Err("this build of Core has no ONNX Runtime, and reads `.n4a` alone: build it with the feature `onnx-runtime`".into()),
        };
        let bytes = StateBytes::from(bytes);
        Ok(Self { bytes, model })
    }

    pub(crate) fn predict(&self, x: &NumericMatrix) -> Result<Prediction, String> {
        match &self.model {
            Model::Archive(archive) => predict_archive(archive, x),
            #[cfg(feature = "onnx-runtime")]
            Model::Onnx(graph) => graph.predict(x),
        }
    }
}

/// A class as text: `3` for the number 3.0.
fn class_text(value: &Value) -> String {
    match (value.as_str(), value.as_f64()) {
        (Some(text), _) => text.to_owned(),
        (_, Some(number)) => number.to_string(),
        _ => value.to_string(),
    }
}

/// Rows of numbers of an answer. A single target has no list for each row.
fn matrix(value: &Value) -> Option<NumericMatrix> {
    let rows = value.as_array()?;
    let mut values = Vec::new();
    for row in rows {
        match row.as_array() {
            Some(row) => values.extend(row.iter().map(Value::as_f64).collect::<Option<Vec<_>>>()?),
            None => values.push(row.as_f64()?),
        }
    }
    let cols = values.len().checked_div(rows.len())?;
    let rows = rows.len();
    Some(NumericMatrix {
        rows,
        cols,
        values: values.into(),
    })
}

fn predict_archive(archive: &OwnedN4a, x: &NumericMatrix) -> Result<Prediction, String> {
    let library = crate::methods_library::configured_source();
    let library = library.ok_or("no library of Methods is loaded")?;
    let rows = x.values.chunks(x.cols.max(1)).collect::<Vec<_>>();
    let answer = super::host::with_same_hosts(|| {
        crate::n4a_owner_native::predict_rows(
            archive,
            &json!({"x": rows}),
            &library,
            "run:predict:file",
        )
    });
    let answer = answer.map_err(|error| error.to_string())?;
    let texts = |value: &Value| {
        let values = value.as_array()?;
        Some(values.iter().map(class_text).collect::<Vec<_>>())
    };
    let classes = texts(&answer["class_names"]);
    Ok(Prediction {
        labels: classes.as_ref().and_then(|_| texts(&answer["y_pred"])),
        values: match classes {
            None => matrix(&answer["y_pred"]),
            Some(_) => None,
        },
        scores: matrix(&answer["y_proba"]),
        classes,
    })
}

/// What the rows of a fit say of a model, in front of its bytes in the state.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
struct Reading {
    /// For a classifier: its classes in the dataset, in the order of its scores.
    classes: Option<Vec<i64>>,
    /// Its names for them.
    names: Option<Vec<String>>,
    /// The scores of a network are no probabilities: they need a softmax.
    logits: bool,
}

struct Fitted {
    model: Arc<ModelBytes>,
    reading: Reading,
}

impl Fitted {
    /// The fit of a trained model: what its outputs are in this dataset.
    fn of(model: Arc<ModelBytes>, call: &HostCall<'_>) -> Result<Self, HostError> {
        let mut reading = Reading::default();
        if call.task.role != Some("classifier") {
            return Ok(Self { model, reading });
        }
        let (x, y) = call
            .rows
            .x
            .zip(call.rows.y)
            .ok_or_else(|| refused("the fit of a classifier has no rows or no classes"))?;
        let few = x.rows.min(64);
        let few = NumericMatrix {
            rows: few,
            cols: x.cols,
            values: x.values[..few * x.cols].to_vec().into(),
        };
        let found = model.predict(&few).map_err(refused)?;
        let known = call.rows.class_names.first();
        let numbers: Vec<i64> = match known {
            Some(names) => (0..names.len() as i64).collect(),
            None => {
                let numbers = y.values.iter().map(|value| *value as i64);
                numbers.collect::<BTreeSet<_>>().into_iter().collect()
            }
        };
        let Some(classes) = found.classes else {
            let scores = found
                .values
                .ok_or_else(|| refused("this model gives no numbers"))?;
            if scores.cols != numbers.len() && !(scores.cols == 1 && numbers.len() == 2) {
                return Err(refused(format!(
                    "the trained model gives {} outputs, and the dataset has {} classes. A classifier has one output for each class, in the order of their names",
                    scores.cols,
                    numbers.len()
                )));
            }
            let inside = scores.values.iter().all(|value| (0. ..=1.).contains(value));
            let whole = scores.cols == 1
                || scores
                    .values
                    .chunks(scores.cols)
                    .all(|row| (row.iter().sum::<f64>() - 1.).abs() < 1e-3);
            reading.logits = !(inside && whole);
            reading.classes = Some(numbers);
            return Ok(Self { model, reading });
        };
        let number = |name: &String| match known {
            Some(names) => names.iter().position(|own| own == name).map(|at| at as i64),
            None => name.parse().ok(),
        };
        let found = classes.iter().map(|name| {
            number(name).ok_or_else(|| {
                let of = known.map_or("numbers".to_owned(), |names| names.join(", "));
                refused(format!("the trained model knows the class `{name}`, which this dataset does not have. Its classes are {}, and those of the dataset {of}", classes.join(", ")))
            })
        });
        reading.classes = Some(found.collect::<Result<_, _>>()?);
        reading.names = Some(classes);
        Ok(Self { model, reading })
    }

    fn state(&self) -> Result<StateBytes, HostError> {
        let mut state = serde_json::to_vec(&self.reading).map_err(refused)?;
        state.push(b'\n');
        state.extend_from_slice(&self.model.bytes);
        Ok(StateBytes::from(state))
    }

    fn open(state: &[u8]) -> Result<Self, HostError> {
        let line = state.iter().position(|byte| *byte == b'\n');
        let line = line.ok_or_else(|| refused("the state of a trained file has no first line"))?;
        let reading = serde_json::from_slice(&state[..line]).map_err(refused)?;
        let model = Arc::new(ModelBytes::open(state[line + 1..].to_vec()).map_err(refused)?);
        Ok(Self { model, reading })
    }

    /// The probabilities of each class of the reading.
    fn scores(&self, found: &Prediction) -> Option<NumericMatrix> {
        if self.reading.names.is_some() {
            return found.scores.clone();
        }
        let raw = found.values.as_ref()?;
        let logits = self.reading.logits;
        let mut values = Vec::with_capacity(raw.values.len() * 2);
        for row in raw.values.chunks(raw.cols.max(1)) {
            if let [value] = row {
                let positive = if logits {
                    1. / (1. + (-value).exp())
                } else {
                    *value
                };
                values.extend([1. - positive, positive]);
                continue;
            }
            let top = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights = row
                .iter()
                .map(|v| if logits { (v - top).exp() } else { *v });
            let sum = if logits {
                weights.clone().sum::<f64>()
            } else {
                1.
            };
            values.extend(weights.map(|weight| weight / sum));
        }
        let cols = raw.cols.max(2);
        Some(NumericMatrix {
            rows: raw.rows,
            cols,
            values: values.into(),
        })
    }

    fn answer(
        &self,
        action: HostAction,
        x: &NumericMatrix,
    ) -> Result<Option<NumericMatrix>, HostError> {
        let found = self.model.predict(x).map_err(refused)?;
        let Some(classes) = &self.reading.classes else {
            // A classifier that prepares the columns of another model gives its probabilities.
            let values = found.values.or(found.scores);
            return values.map(Some).ok_or_else(|| refused("this model gives no numbers: a classifier without probabilities gives no columns"));
        };
        let scores = self.scores(&found);
        if action == HostAction::PredictProba {
            return Ok(scores);
        }
        let numbers: Option<Vec<f64>> = match (&found.labels, &self.reading.names) {
            (Some(labels), Some(names)) => {
                let at = |label: &String| names.iter().position(|name| name == label);
                let numbers = labels
                    .iter()
                    .map(|label| at(label).map(|at| classes[at] as f64));
                numbers.collect()
            }
            _ => scores.map(|scores| {
                let rows = scores.values.chunks(scores.cols.max(1));
                rows.map(|row| {
                    let best = (0..row.len())
                        .fold(0, |best, at| if row[at] > row[best] { at } else { best });
                    classes[best] as f64
                })
                .collect()
            }),
        };
        let values = numbers
            .ok_or_else(|| refused("the trained model gives a class that it does not name"))?;
        Ok(Some(NumericMatrix {
            rows: values.len(),
            cols: 1,
            values: values.into(),
        }))
    }
}

/// The host of `file:TrainedOperator`.
#[derive(Default)]
pub(crate) struct FileHost {
    /// The files of this run, by their digest: each one is read once.
    files: Mutex<HashMap<String, Arc<ModelBytes>>>,
    fitted: Mutex<HashMap<u64, Arc<Fitted>>>,
    last: AtomicU64,
}

impl FileHost {
    fn model(&self, params: &BTreeMap<String, Value>) -> Result<Arc<ModelBytes>, HostError> {
        let text = |name: &str| params.get(name).and_then(Value::as_str);
        let file = text("file").ok_or_else(|| refused("a trained operator needs its `file`"))?;
        let wanted = text("sha256");
        let mut files = self.files.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(model) = wanted.and_then(|digest| files.get(digest)) {
            return Ok(Arc::clone(model));
        }
        let (bytes, digest) = read_file(file).map_err(refused)?;
        if wanted.is_some_and(|wanted| wanted != digest) {
            return Err(refused(format!("the file `{file}` is not the one of the recipe: its content has changed. Write its path in the recipe again to use the new one")));
        }
        let model =
            ModelBytes::open(bytes).map_err(|error| refused(format!("`{file}`: {error}")))?;
        let model = Arc::new(model);
        files.insert(digest, Arc::clone(&model));
        Ok(model)
    }

    fn keep(&self, fitted: Fitted) -> HostAnswer {
        let handle = self.last.fetch_add(1, Ordering::Relaxed) + 1;
        let classes = fitted.reading.classes.clone();
        let mut all = self.fitted.lock().unwrap_or_else(PoisonError::into_inner);
        all.insert(handle, Arc::new(fitted));
        HostAnswer {
            handle: Some(handle),
            classes,
            ..HostAnswer::default()
        }
    }

    fn of(&self, call: &HostCall<'_>) -> Result<Arc<Fitted>, HostError> {
        let all = self.fitted.lock().unwrap_or_else(PoisonError::into_inner);
        let fitted = call.handle.and_then(|handle| all.get(&handle));
        fitted
            .cloned()
            .ok_or_else(|| refused("this trained model is released"))
    }
}

/// The bytes of a file with their digest.
pub(crate) fn read_file(file: &str) -> Result<(Vec<u8>, String), String> {
    if !Path::new(file).is_file() {
        return Err(format!("There is no model file `{file}`."));
    }
    let bytes = std::fs::read(file).map_err(|error| format!("{file}: {error}"))?;
    let digest = crate::archive_codec::sha256(&bytes);
    Ok((bytes, digest))
}

impl Host for FileHost {
    fn language(&self) -> &str {
        LANGUAGE
    }

    fn call(&self, call: &HostCall<'_>) -> Result<HostAnswer, HostError> {
        let x = || call.rows.x.ok_or_else(|| refused("this call has no rows"));
        match call.action {
            HostAction::Describe if call.operator != TRAINED_OPERATOR => Ok(HostAnswer::default()),
            HostAction::Describe => {
                let text = |name: &str| json!({"name": name, "type": "string", "required": name == "file"});
                let answer = json!({"operator": {
                    "roles": ["transformer", "regressor", "classifier"],
                    "capabilities": ["trained", "stateless", "predict_proba"],
                    "inputs": {"x": "required", "y": "optional", "sample_weight": "none", "groups": "none", "metadata": "none"},
                    "params": [text("file"), text("name"), text("sha256")],
                    "library": format!("nirs4all {}", env!("CARGO_PKG_VERSION")),
                }});
                serde_json::from_value(answer).map_err(refused)
            }
            HostAction::Fit => {
                let model = match call.state {
                    Some(state) => Fitted::open(state)?.model,
                    None => self.model(call.params)?,
                };
                Ok(self.keep(Fitted::of(model, call)?))
            }
            HostAction::Load => {
                let state = call
                    .state
                    .ok_or_else(|| refused("this model has no state"))?;
                Ok(self.keep(Fitted::open(state)?))
            }
            HostAction::Export => {
                let state = Some(self.of(call)?.state()?);
                Ok(HostAnswer {
                    state,
                    ..HostAnswer::default()
                })
            }
            HostAction::Transform | HostAction::Predict | HostAction::PredictProba => {
                let values = self.of(call)?.answer(call.action, x()?)?;
                Ok(HostAnswer {
                    values,
                    ..HostAnswer::default()
                })
            }
            HostAction::Release => {
                let mut all = self.fitted.lock().unwrap_or_else(PoisonError::into_inner);
                call.handle.and_then(|handle| all.remove(&handle));
                Ok(HostAnswer::default())
            }
            _ => Err(refused(
                "a trained file predicts or transforms, and does nothing else",
            )),
        }
    }
}

#[cfg(feature = "onnx-runtime")]
mod onnx {
    use super::{NumericMatrix, Prediction};
    use ort::session::Session;
    use ort::value::{DynMapValueType, DynValue, Tensor, TensorElementType, ValueType};
    use std::collections::HashMap;
    use std::sync::{Mutex, PoisonError};

    pub(super) struct Graph {
        session: Mutex<Session>,
        input: String,
        double: bool,
        shape: Vec<i64>,
        /// The names of the classes that the graph writes, in the order of its scores.
        classes: Option<Vec<String>>,
    }

    fn failed(error: impl std::fmt::Display) -> String {
        format!("ONNX Runtime: {error}")
    }

    /// The name that the system gives to the library when `ORT_DYLIB_PATH` does not say where it is.
    const LIBRARY: &str = if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    };

    impl Graph {
        pub(super) fn open(bytes: &[u8]) -> Result<Self, String> {
            let library = std::env::var_os("ORT_DYLIB_PATH").unwrap_or_else(|| LIBRARY.into());
            let environment = ort::init_from(&library).map_err(|error| {
                format!("an `.onnx` model needs ONNX Runtime 1.23 or later, and `{}` is not found. Install it, and write the path of its library in the environment variable ORT_DYLIB_PATH ({error})", library.to_string_lossy())
            })?;
            environment.commit();
            let builder = Session::builder().map_err(failed)?;
            let mut builder = builder.with_intra_threads(1).map_err(failed)?;
            let session = builder.commit_from_memory(bytes).map_err(failed)?;
            let [input] = session.inputs() else {
                return Err(format!(
                    "this `.onnx` has {} inputs, and a step gives it one table",
                    session.inputs().len()
                ));
            };
            let ValueType::Tensor { ty, shape, .. } = input.dtype() else {
                return Err("the input of this `.onnx` is no table of numbers".into());
            };
            let double = match ty {
                TensorElementType::Float32 => false,
                TensorElementType::Float64 => true,
                other => return Err(format!("the input of this `.onnx` has the type {other}, and a step gives it numbers of 32 or 64 bits")),
            };
            let shape = shape.to_vec();
            if !(2..=3).contains(&shape.len()) {
                return Err(format!(
                    "the input of this `.onnx` has {} axes, and a step gives it a table",
                    shape.len()
                ));
            }
            let input = input.name().to_owned();
            Ok(Self {
                input,
                double,
                shape,
                classes: class_labels(bytes),
                session: Mutex::new(session),
            })
        }

        pub(super) fn predict(&self, x: &NumericMatrix) -> Result<Prediction, String> {
            let (rows, cols) = (x.rows as i64, x.cols as i64);
            let shape = match self.shape.as_slice() {
                [_, _, 1] => vec![rows, cols, 1],
                [_, _, _] => vec![rows, 1, cols],
                _ => vec![rows, cols],
            };
            let wanted = self.shape.iter().skip(1).product::<i64>();
            if self.shape.iter().skip(1).all(|size| *size > 0) && wanted != cols {
                return Err(format!(
                    "this `.onnx` was trained on {wanted} columns, and receives {cols}"
                ));
            }
            let input: DynValue = match self.double {
                true => Tensor::from_array((shape, x.values.to_vec()))
                    .map_err(failed)?
                    .into_dyn(),
                false => {
                    let values: Vec<f32> = x.values.iter().map(|value| *value as f32).collect();
                    Tensor::from_array((shape, values))
                        .map_err(failed)?
                        .into_dyn()
                }
            };
            let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
            let outputs = session
                .run(ort::inputs![self.input.as_str() => input])
                .map_err(failed)?;
            let mut found = Prediction {
                values: None,
                labels: None,
                scores: None,
                classes: self.classes.clone(),
            };
            let mut numbers = None;
            for (_, output) in outputs.iter() {
                if let Ok((_, labels)) = output.try_extract_strings() {
                    found.labels = Some(labels);
                } else if let Ok((_, labels)) = output.try_extract_tensor::<i64>() {
                    found.labels = Some(labels.iter().map(i64::to_string).collect());
                } else if let Ok((_, values)) = output.try_extract_tensor::<f32>() {
                    let values = values.iter().map(|value| f64::from(*value)).collect();
                    numbers = numbers.or(Some(values));
                } else if let Ok((_, values)) = output.try_extract_tensor::<f64>() {
                    numbers = numbers.or(Some(values.to_vec()));
                } else if let Ok(maps) = output.try_extract_sequence::<DynMapValueType>() {
                    let mut values = Vec::new();
                    for map in maps {
                        let row: HashMap<String, f32> = match map.try_extract_map::<i64, f32>() {
                            Ok(row) => row
                                .into_iter()
                                .map(|(key, value)| (key.to_string(), value))
                                .collect(),
                            Err(_) => map.try_extract_map::<String, f32>().map_err(failed)?,
                        };
                        let classes = found.classes.get_or_insert_with(|| {
                            let mut names: Vec<_> = row.keys().cloned().collect();
                            names.sort();
                            names
                        });
                        for name in classes {
                            values.push(f64::from(
                                *row.get(name)
                                    .ok_or("this `.onnx` does not score each class")?,
                            ));
                        }
                    }
                    numbers = Some(values);
                }
            }
            let numbers = numbers.map(|values: Vec<f64>| {
                let cols = values.len().checked_div(x.rows).unwrap_or(0);
                NumericMatrix {
                    rows: x.rows,
                    cols,
                    values: values.into(),
                }
            });
            match found.classes {
                // Two classes can have one score.
                Some(ref names) => {
                    found.scores = numbers.filter(|scores| scores.cols == names.len())
                }
                None => found.values = numbers,
            }
            if found.values.is_none() && found.labels.is_none() && found.scores.is_none() {
                return Err("this `.onnx` gives no numbers and no classes".into());
            }
            Ok(found)
        }
    }

    /// The fields of a protobuf message: number, whole number, bytes.
    fn fields(mut bytes: &[u8]) -> impl Iterator<Item = (u64, u64, &[u8])> {
        fn number(bytes: &mut &[u8]) -> Option<u64> {
            let mut value = 0;
            for at in 0..10 {
                let (first, rest) = bytes.split_first()?;
                *bytes = rest;
                value |= u64::from(first & 0x7f) << (7 * at);
                if first & 0x80 == 0 {
                    return Some(value);
                }
            }
            None
        }
        std::iter::from_fn(move || {
            let key = number(&mut bytes)?;
            let (whole, size) = match key & 7 {
                0 => (number(&mut bytes)?, 0),
                1 => (0, 8),
                2 => (0, number(&mut bytes)? as usize),
                5 => (0, 4),
                _ => return None,
            };
            let (block, rest) = bytes.split_at_checked(size)?;
            bytes = rest;
            Some((key >> 3, whole, block))
        })
    }

    /// The attribute `classlabels_*` of the last classifier of a graph.
    fn class_labels(model: &[u8]) -> Option<Vec<String>> {
        const GRAPH: u64 = 7;
        const NODE: u64 = 1;
        const ATTRIBUTE: u64 = 5;
        let inside = |bytes, wanted| fields(bytes).filter(move |(field, ..)| *field == wanted);
        let graphs = inside(model, GRAPH).flat_map(|(_, _, graph)| inside(graph, NODE));
        let attributes = graphs.flat_map(|(_, _, node)| inside(node, ATTRIBUTE));
        let named = attributes.filter_map(|(_, _, attribute)| {
            let name = inside(attribute, 1).next()?.2;
            name.starts_with(b"classlabels_").then_some(attribute)
        });
        let mut labels = Vec::new();
        let attribute = named.last()?;
        for (field, whole, block) in fields(attribute) {
            match (field, block.is_empty()) {
                (8, true) => labels.push((whole as i64).to_string()),
                (8, false) => {
                    // A packed list has no keys: each number is read as a field of its own.
                    let mut rest = block;
                    while !rest.is_empty() {
                        let end = rest.iter().position(|byte| byte & 0x80 == 0)? + 1;
                        let value = rest[..end].iter().enumerate();
                        let value = value.fold(0u64, |sum, (at, byte)| {
                            sum | u64::from(byte & 0x7f) << (7 * at)
                        });
                        labels.push((value as i64).to_string());
                        rest = &rest[end..];
                    }
                }
                (9, _) => labels.push(String::from_utf8_lossy(block).into_owned()),
                _ => {}
            }
        }
        (!labels.is_empty()).then_some(labels)
    }
}

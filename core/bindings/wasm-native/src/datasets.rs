//! The datasets that a page holds, and what its calls read. A dataset crosses as a frame, with its
//! matrices as arrays beside it: no text holds a number of the user.
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dag_ml_data_crate::frame::Frame;
use dag_ml_data_crate::Numbers;
use js_sys::{Array, Float64Array, Function, Uint8Array};
use nirs4all_io_core::dataset::CheckedDataset;
use serde_json::{json, Value};
use wasm_bindgen::prelude::*;

use crate::commands::{attempt, refusal, text};
use crate::dataset_read::{self, EditableView};
use crate::pipeline_robustness;
use crate::request::Request;

/// A dataset of a page, as Core made it.
#[wasm_bindgen]
pub struct DatasetHandle {
    dataset: CheckedDataset,
    warnings: Vec<String>,
    view: Option<EditableView>,
}

#[wasm_bindgen]
impl DatasetHandle {
    /// Read the JSON text `request` of a dataset. `frame` has what the page declares, or a dataset
    /// that Core wrote, and `arrays` the numbers of its matrices. The files that the request names
    /// are `files`, by their `names`.
    #[wasm_bindgen(constructor)]
    pub fn new(
        request: &str,
        frame: Option<Vec<u8>>,
        arrays: Vec<Float64Array>,
        names: Vec<String>,
        files: Vec<Uint8Array>,
    ) -> Result<Self, JsError> {
        let mut given = HashMap::new();
        for (name, bytes) in names.into_iter().zip(files) {
            let path = PathBuf::from(&name);
            if given.insert(path, bytes.to_vec()).is_some() {
                return Err(JsError::new(&format!("Two files have the name `{name}`")));
            }
        }
        let frame = frame.as_deref().map(Frame::read).transpose()?;
        let lent = arrays
            .iter()
            .map(|array| Some(Numbers::from(array.to_vec())));
        let data = frame.map(|frame| (frame, lent.collect::<Vec<_>>()));
        let request = serde_json::from_str(request)?;
        let read = dataset_read::read_request(request, Arc::new(given), data);
        let read = read.map_err(|error| JsError::new(&error))?;
        Ok(Self {
            dataset: read.dataset,
            warnings: read.warnings,
            view: read.view,
        })
    }

    /// What the user must know of this dataset.
    pub fn warnings(&self) -> Vec<String> {
        self.warnings.clone()
    }

    /// The bytes of the dataset, which `new` reads again. When the page asked for the edits, they
    /// have the file `view`, and the first arrays have one line for each of its rows.
    pub fn frame(&self) -> Vec<u8> {
        dataset_read::dataset_bytes(&self.dataset, self.view.as_ref())
    }

    /// The written form of the dataset, as JSON.
    pub fn record(&self) -> String {
        self.dataset.record().to_string()
    }
}

/// What a call reads: its JSON text, the datasets that it names by their numbers, `{"frame": 0}`,
/// or the new rows that it names `x`.
#[wasm_bindgen]
pub struct Asked {
    pub(crate) text: String,
    datasets: Vec<CheckedDataset>,
    rows: Option<(Vec<u8>, Vec<f64>)>,
}

#[wasm_bindgen]
impl Asked {
    #[wasm_bindgen(constructor)]
    pub fn new(text: String) -> Self {
        Self {
            text,
            datasets: Vec::new(),
            rows: None,
        }
    }

    /// Add the next dataset. The page keeps it.
    pub fn with(&mut self, dataset: &DatasetHandle) {
        self.datasets.push(dataset.dataset.clone());
    }

    /// Add new rows: a frame with one array `x`, whose numbers are beside it, row after row.
    pub fn with_rows(&mut self, frame: Vec<u8>, x: Vec<f64>) {
        self.rows = Some((frame, x));
    }
}

impl Asked {
    pub(crate) fn fields(&self) -> Result<Value, String> {
        serde_json::from_str(&self.text).map_err(text)
    }

    pub(crate) fn request(self) -> Result<Request, String> {
        let mut fields = self.fields()?;
        let Some((frame, x)) = self.rows else {
            return Request::new(fields, self.datasets);
        };
        if let Some(fields) = fields.as_object_mut() {
            fields.shift_remove("x");
        }
        let frame = Frame::read(&frame).map_err(text)?;
        let rows = json!({"x": {"frame": 0}});
        let (rows, _) = Request::of_frames(rows, vec![(frame, vec![Some(x.into())])])?;
        Ok(Request {
            rows: rows.rows,
            ..Request::new(fields, self.datasets)?
        })
    }
}

/// Ask about the rows of the view in `frame`, or change them. The answer is a frame.
#[wasm_bindgen]
pub fn view_command(
    command: &str,
    frame: &[u8],
    host: Option<Function>,
    javascript: bool,
) -> Result<Vec<u8>, JsError> {
    let view = dataset_read::view_command(command);
    let view = view.ok_or_else(|| JsError::new(&refusal(command)))?;
    attempt(host, javascript, || view(frame))
}

/// The datasets of a request after one change of their spectra, each one a [`DatasetHandle`].
#[wasm_bindgen]
pub fn changed_datasets(
    asked: Asked,
    host: Option<Function>,
    javascript: bool,
) -> Result<Array, JsError> {
    let (datasets, _) = attempt(host, javascript, || {
        pipeline_robustness::changed_datasets(&asked.request()?, Path::new("wasm"))
    })?;
    let held = datasets.into_iter().map(|dataset| DatasetHandle {
        dataset,
        warnings: Vec::new(),
        view: None,
    });
    Ok(held.map(JsValue::from).collect())
}

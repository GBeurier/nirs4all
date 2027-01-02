//! The dataset of a run from files, a folder, a configuration or arrays, and the questions of a
//! host about its rows. IO has the rules, and every language sends the same requests.
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use dag_ml_data_crate::frame::{Array, Column, Frame, Order, Table};
use dag_ml_data_crate::{Matrix, Numbers};
use nirs4all_io_core::dataset::{
    dataset_view, signal_request, signal_result, Built, CheckedDataset, Dataset, DatasetView,
    FrameTables, GivenRows, Message, Parts, Source, Values,
};
use nirs4all_io_crate::api::LoadLimits;
use nirs4all_io_crate::read_dataset::{
    build_dataset, dataset_document, given_rows, DatasetRequest, MemoryTable,
};
use serde::Deserialize;
use serde_json::{json, Value};

/// The bytes of the files that a page supplies, by their path.
pub type Files = Arc<HashMap<PathBuf, Vec<u8>>>;

/// A frame of a host, with the numbers of the arrays that it lends: see [`Dataset::from_frame`].
pub type Given<'a> = (Frame<'a>, Vec<Option<Numbers>>);

/// The file of a frame that has the rows and the marks of a host.
pub(crate) const VIEW: &str = "view";

/// A dataset, and what its user must know.
pub struct ReadDataset {
    pub dataset: CheckedDataset,
    pub warnings: Vec<String>,
    /// None when the host asks for no edits, and for rows that nobody can edit.
    pub view: Option<EditableView>,
}

/// The rows that a host edits. It keeps their numbers.
pub struct EditableView {
    pub view: DatasetView,
    /// The row of the matrices of each row of the view, when their order is another one.
    pub order: Option<Vec<u32>>,
    /// The matrix of each source as the user gave it. Empty for a finished dataset.
    matrices: Vec<Parts>,
}

impl EditableView {
    fn new(rows: GivenRows) -> Result<Self, String> {
        let matrices = rows.sources.iter().filter_map(|one| one.numbers.clone());
        let matrices = matrices.collect();
        let (view, order) = DatasetView::new(rows)?;
        Ok(Self {
            view,
            order,
            matrices,
        })
    }

    /// The rows of a finished dataset. Only tables of numbers have rows that a host edits, and a
    /// dataset with the rows of a transfer partition apart has none: an edit would lose them.
    pub(crate) fn open(data: &Dataset) -> Result<Option<Self>, String> {
        let is_table =
            |source: &Source| matches!((&*source.axes, &source.values), ([_], Values::Numbers(_)));
        if !data.domains.is_empty() || !data.sources.iter().all(is_table) {
            return Ok(None);
        }
        let view = DatasetView::open(data)?;
        Ok(Some(Self {
            view,
            order: None,
            matrices: Vec::new(),
        }))
    }

    /// The same for a dataset that is only read: a run can use rows that nobody can edit, as copies
    /// that are between the measured rows.
    fn of_read(data: &Dataset) -> Option<Self> {
        Self::open(data).ok().flatten()
    }

    /// A frame with the rows, in the file `view`. The table `order` has the row of the matrices of
    /// the user for each of them, when they have another order.
    pub fn frame(&self) -> Frame<'static> {
        let order = self.order.iter().map(|order| {
            let rows = order.iter().map(|row| f64::from(*row));
            Table {
                name: "order".into(),
                rows: order.len(),
                notes: Cow::default(),
                columns: vec![("row".into(), Column::Int(rows.collect()))],
            }
        });
        Frame {
            record: Cow::Owned(json!({})),
            files: vec![(VIEW.into(), Cow::Owned(self.view.write()))],
            tables: order.collect(),
            ..Frame::default()
        }
    }

    /// The matrices with one line for each row of the view.
    fn arrays(&self) -> Vec<Array<'static>> {
        let array = |(at, matrix): (usize, &Parts)| {
            let lines = match &self.order {
                Some(order) => order.iter().map(|row| *row as usize).collect(),
                None => (0..matrix.len()).collect::<Vec<_>>(),
            };
            let cells = lines.iter().flat_map(|line| matrix.line(*line));
            Array {
                name: format!("source {at}").into(),
                shape: vec![lines.len(), matrix.width()],
                order: Order::Row,
                numbers: Some(cells.copied().collect()),
            }
        };
        self.matrices.iter().enumerate().map(array).collect()
    }
}

/// The bytes of a dataset, which a host keeps and gives to each call. With `editable`, they have
/// the rows of its view too, and the first arrays have one line for each of these rows.
pub fn dataset_bytes(dataset: &CheckedDataset, editable: Option<&EditableView>) -> Vec<u8> {
    let Some(editable) = editable else {
        return dataset.frame().frame().write();
    };
    let mut rows = editable.frame();
    if !dataset.domains.is_empty() && !editable.matrices.is_empty() {
        // The dataset has the rows of a transfer partition apart. Its view has them all.
        rows.tables.clear();
        rows.arrays = editable.arrays();
        return rows.write();
    }
    let made = dataset.frame();
    let mut frame = made.frame();
    frame.files.append(&mut rows.files);
    frame.tables.append(&mut rows.tables);
    frame.write()
}

/// What a request with arrays can have beside them.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct BesideArrays {
    editable: bool,
}

/// Read a request of IO, `nirs4all_io::read_dataset::DatasetRequest`. The second value has the
/// warnings.
pub fn read_dataset(request: Value) -> Result<(CheckedDataset, Vec<String>), String> {
    let read = read_request(request, Files::default(), None)?;
    Ok((read.dataset, read.warnings))
}

/// Read the dataset that a request names: files, a configuration, or the file of a written dataset.
/// `beside` has the `folds`, the `repetition` and the `aggregate` that replace those of the files.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn read_named(
    input: Value,
    beside: serde_json::Map<String, Value>,
) -> Result<(CheckedDataset, Vec<String>), String> {
    let request = DatasetRequest {
        input: Some(input),
        rows: beside,
        ..DatasetRequest::default()
    };
    let (built, _) = of_files(request)?;
    Ok((built.dataset.check()?, built.warnings))
}

/// Read a request of IO, or the dataset that `data` declares. Beside an `input`, `data` has the
/// tables in memory that it names, and a table `rows` with columns such as `row.name` and
/// `target.protein`, which take the place of those fields: see [`FrameTables`]. `operands` has the other inputs of the
/// steps of the run: they are checked against the dataset. With `"editable": true`, the answer has
/// the rows for the edits of a host.
pub fn read_request(
    mut request: Value,
    files: Files,
    data: Option<Given<'_>>,
) -> Result<ReadDataset, String> {
    let operands = request
        .as_object_mut()
        .and_then(|own| own.remove("operands"));
    let wrong = |error| format!("the request of a dataset: {error}");
    let of_input = request.get("input").is_some_and(|input| !input.is_null());
    let (built, view) = match data {
        Some(data) if !of_input => {
            let beside = BesideArrays::deserialize(request).map_err(wrong)?;
            of_arrays(data, beside.editable)?
        }
        data => {
            let mut request = DatasetRequest::deserialize(request).map_err(wrong)?;
            request.files = files;
            if let Some((frame, lent)) = data {
                request.beside = FrameTables::read(frame, lent)?;
            }
            of_files(request)?
        }
    };
    let dataset = built.dataset.check()?;
    check_operands(&dataset, &operands.unwrap_or_default())?;
    Ok(ReadDataset {
        dataset,
        warnings: built.warnings,
        view,
    })
}

type Editable = (Built, Option<EditableView>);

fn of_arrays(data: Given<'_>, editable: bool) -> Result<Editable, String> {
    let (frame, lent) = data;
    if editable && !has_dataset(&frame) && view_of(&frame).is_none() {
        let rows = GivenRows::from_frame(frame, lent)?;
        let view = EditableView::new(rows.clone())?;
        return Ok((rows.build()?, Some(view)));
    }
    let built = dataset_of_frame((frame, lent))?;
    let view = editable.then(|| EditableView::of_read(&built.dataset));
    Ok((built, view.flatten()))
}

fn of_files(mut request: DatasetRequest) -> Result<Editable, String> {
    if let Some(record) = written(&request) {
        let editable = request.editable;
        let built = of_record(record, request)?;
        let view = editable.then(|| EditableView::of_read(&built.dataset));
        return Ok((built, view.flatten()));
    }
    if !request.editable {
        return Ok((build_dataset(request).map_err(|error| error.message)?, None));
    }
    let tables = std::mem::take(&mut request.tables).into_iter();
    let tables = tables.map(MemoryTable::into_source);
    let tables = tables.collect::<Result<_, _>>();
    let tables = tables.map_err(|error| error.message)?;
    let read = given_rows(request, tables, LoadLimits::unlimited());
    let (rows, mut warnings) = read.map_err(|error| error.message)?;
    let view = EditableView::new(rows.clone())?;
    let built = rows.build()?;
    warnings.extend(built.warnings);
    let dataset = built.dataset;
    Ok((Built { dataset, warnings }, Some(view)))
}

/// A written dataset. The `rows` of the request can give it another name, its folds and its scans.
fn of_record(mut record: Value, mut request: DatasetRequest) -> Result<Built, String> {
    let beside = ["name", "folds", "repetition", "aggregate"];
    let is_beside = |name: &String| beside.contains(&name.as_str());
    let others = request.target.is_some()
        || request.metadata.is_some()
        || !request.beside.rows.is_empty()
        || !request.matrices.is_empty();
    if others || !request.rows.keys().all(is_beside) {
        // IO refuses the other fields beside a written dataset.
        return build_dataset(request).map_err(|error| error.message);
    }
    let mut item = std::mem::take(&mut request.rows);
    item.retain(|_, value| !value.is_null());
    if item.get("folds") == Some(&json!([])) {
        return Err("`folds` lists no folds".into());
    }
    match item.shift_remove("name") {
        None => {}
        Some(Value::String(name)) if name.trim().is_empty() => {}
        Some(name @ Value::String(_)) => record["dataset"]["name"] = name,
        Some(_) => return Err("the `name` of a dataset is a text".into()),
    }
    item.insert("dataset".into(), record);
    Dataset::from_item(&item.into())
}

/// The dataset in its written form that is the input of a request, or the file of one.
fn written(request: &DatasetRequest) -> Option<Value> {
    let document = match &request.input {
        Some(Value::String(path)) => {
            let path = request.base_dir.clone().unwrap_or_default().join(path);
            let known = path.extension();
            if !known.is_some_and(|known| ["json", "yaml", "yml"].iter().any(|one| known == *one)) {
                return None;
            }
            let supplied = request.files.get(&path);
            let document = match supplied.map(|bytes| std::str::from_utf8(bytes)) {
                Some(Ok(text)) => dataset_document(text, false),
                Some(Err(_)) => return None,
                None => dataset_document(&path.to_string_lossy(), true),
            };
            document.unwrap_or_default()
        }
        input => input.clone().unwrap_or_default(),
    };
    let schema = document["schema"].as_str().unwrap_or_default();
    let known = schema.starts_with("nirs4all.dataset.v");
    known.then_some(document)
}

/// Whether a frame holds a dataset that Core wrote.
fn has_dataset(frame: &Frame<'_>) -> bool {
    !frame.record["schema"].is_null() || !frame.record["dataset"].is_null()
}

fn view_of<'a>(frame: &'a Frame<'_>) -> Option<&'a [u8]> {
    let mut files = frame.files.iter();
    files
        .find(|(name, _)| name == VIEW)
        .map(|(_, view)| &**view)
}

/// The dataset of a frame: one that Core wrote, what a host declares, or the file `view` of a host
/// with the matrix of each source.
pub fn dataset_of_frame((frame, lent): Given<'_>) -> Result<Built, String> {
    let Some(view) = view_of(&frame).filter(|_| !has_dataset(&frame)) else {
        return Dataset::from_frame(frame, lent);
    };
    let view = DatasetView::read_from(view)?;
    let numbers = matrices(frame.arrays, lent)?.into_iter();
    view.dataset(numbers.map(Parts::from).collect())
}

/// The arrays of a frame, with one line for each row. `lent` has the numbers that the host keeps.
fn matrices(arrays: Vec<Array<'_>>, lent: Vec<Option<Numbers>>) -> Result<Vec<Matrix>, String> {
    let lent = lent.into_iter().chain(std::iter::repeat(None));
    let made = arrays.into_iter().zip(lent).map(|(array, lent)| {
        if lent.is_none() && array.order == Order::Column {
            return Err(format!("the array `{}` is not in row order", array.name));
        }
        let numbers = lent.or_else(|| Some(array.numbers?.into_owned().into()));
        let numbers =
            numbers.ok_or_else(|| format!("the array `{}` has no numbers", array.name))?;
        let fits = numbers.len() == array.shape.iter().product::<usize>();
        let rows = array.shape.first().filter(|_| fits);
        let matrix = rows.and_then(|rows| Matrix::from_numbers(numbers, *rows));
        matrix.ok_or_else(|| {
            format!(
                "the array `{}` has not the numbers of its shape {:?}",
                array.name, array.shape
            )
        })
    });
    made.collect()
}

/// Refuse operands of a run that are not named, or that have the name of a partition of the dataset.
pub fn check_operands(data: &CheckedDataset, given: &Value) -> Result<(), String> {
    if given.is_null() {
        return Ok(());
    }
    if !given.is_object() {
        return Err("`operands` is an object with the inputs of the steps by name".into());
    }
    let names = given["domains"].as_object().into_iter().flatten();
    match names
        .map(|(name, _)| name)
        .find(|name| data.domains.contains_key(*name))
    {
        Some(name) => Err(format!(
            "the operand `{name}` is also a partition of the dataset: rename one of them"
        )),
        None => Ok(()),
    }
}

/// Run the detector of Methods with the training positions and the axis of IO. `matrix` has the
/// training spectra in binary64, row after row.
#[cfg(not(target_arch = "wasm32"))]
pub fn dataset_signal(info: &Message, matrix: &[u8]) -> Result<Value, String> {
    let (cells, _) = matrix.as_chunks::<8>();
    detected(info, cells.iter().map(|cell| f64::from_le_bytes(*cell)))
}

fn detected(info: &Message, cells: impl Iterator<Item = f64>) -> Result<Value, String> {
    use crate::procedure_charts::{run_procedure, ProcedureChartSource};
    let request = signal_request(info);
    if request["detect"] == false {
        return Ok(request.record);
    }
    let decode = |error: serde_json::Error| error.to_string();
    let names = request.column("sample_ids").map(|names| names.texts());
    let names = names.ok_or("Give the training rows of the source")?;
    let names = (0..names.rows().len()).map(|row| names.text(row).unwrap_or_default().to_owned());
    let axis = request.column("axis");
    let axis = axis.and_then(|axis| axis.numbers().map(|axis| axis.to_vec()));
    let source = ProcedureChartSource {
        sample_ids: names.collect(),
        cols: serde_json::from_value(request["cols"].clone()).map_err(decode)?,
        axis,
        // The detector leaves NaN out, and reads the finite cells.
        x: cells
            .map(|cell| if cell.is_finite() { cell } else { f64::NAN })
            .collect(),
    };
    let operation = serde_json::from_value(request["operation"].clone()).map_err(decode)?;
    let result = run_procedure(&source, &operation, "dataset:signal").map_err(|e| e.to_string())?;
    let record: Value = serde_json::from_str(&result.record_json).map_err(decode)?;
    signal_result(&record["procedure_results"][0]["outputs"])
}

fn read_frame(bytes: &[u8]) -> Result<Frame<'_>, String> {
    Frame::read(bytes).map_err(|error| error.to_string())
}

/// Ask IO about the view of a frame, or change it. The host keeps its matrices.
fn in_view(mut frame: Frame<'_>, kind: &str, operation: &str) -> Result<Vec<u8>, String> {
    let fields = frame.record.to_mut().as_object_mut();
    let fields = fields.ok_or("Give a dataset view and its options")?;
    fields.insert(kind.into(), json!(operation));
    dataset_view(&frame.write())
}

/// A function that takes and gives a frame.
pub(crate) type OnFrames = fn(&[u8]) -> Result<Vec<u8>, String>;

macro_rules! view_commands {
    ($($name:ident: $kind:literal => $operation:literal),+ $(,)?) => {
        $(
            pub fn $name(request: &[u8]) -> Result<Vec<u8>, String> {
                in_view(read_frame(request)?, $kind, $operation)
            }
        )+

        pub(crate) fn view_command(name: &str) -> Option<OnFrames> {
            match name {
                $(stringify!($name) => Some($name),)+
                "x" => Some(x),
                "x_rows" => Some(x_rows),
                "signal_type" => Some(signal_type),
                _ => None,
            }
        }
    };
}

view_commands! {
    add_metadata: "change" => "add_metadata",
    add_metadata_column: "change" => "add_metadata_column",
    add_samples: "change" => "add_samples",
    add_targets: "change" => "add_targets",
    augment_samples: "change" => "augment_samples",
    bands: "ask" => "bands",
    dataset_summary: "ask" => "summary",
    declare: "change" => "declare",
    get_tag: "ask" => "get_tag",
    metadata: "ask" => "metadata",
    metadata_numeric: "ask" => "metadata_numeric",
    remove_tag: "change" => "remove_tag",
    rows: "ask" => "rows",
    set_folds: "change" => "set_folds",
    set_tag: "change" => "set_tag",
    update_metadata: "change" => "update_metadata",
    y: "ask" => "y",
    dataset_places: "ask" => "places",
    dataset_signal_info: "ask" => "signal",
}

/// The rows of the matrices that an answer of IO names.
fn positions(answer: &Message) -> Result<Vec<usize>, String> {
    let column = answer.column("position");
    let places = column.as_ref().and_then(|column| column.numbers());
    let places = places.ok_or("Give the row positions")?;
    Ok(places.iter().map(|place| *place as usize).collect())
}

/// These rows of the matrices, side by side.
fn spectra(matrices: &[Matrix], rows: &[usize]) -> Result<(Vec<f64>, usize), String> {
    if matrices.is_empty() {
        return Err("Give the matrices of the dataset".into());
    }
    let width = matrices.iter().map(Matrix::width).sum();
    let mut cells = Vec::with_capacity(rows.len() * width);
    for row in rows {
        for matrix in matrices {
            if *row >= matrix.len() {
                return Err("Missing row in the source matrix".into());
            }
            cells.extend_from_slice(&matrix[*row]);
        }
    }
    Ok((cells, width))
}

/// The answer to a question about the numbers: the array `x`.
fn selected(mut frame: Frame<'_>, operation: &str) -> Result<Vec<u8>, String> {
    let matrices = matrices(std::mem::take(&mut frame.arrays), Vec::new())?;
    let answer = Message::read_from(&in_view(frame, "ask", operation)?)?;
    let rows = positions(&answer)?;
    let (cells, width) = spectra(&matrices, &rows)?;
    let array = Array {
        name: "x".into(),
        shape: vec![rows.len(), width],
        order: Order::Row,
        numbers: Some(Cow::Owned(cells)),
    };
    let answer = Frame {
        arrays: vec![array],
        ..Frame::default()
    };
    Ok(answer.write())
}

/// Selected spectra with the sources side by side. The arrays of the request are the matrices of
/// the sources.
pub fn x(request: &[u8]) -> Result<Vec<u8>, String> {
    selected(read_frame(request)?, "rows")
}

/// Spectra in the order of the names `sample_ids`, a column or an option of the request.
pub fn x_rows(request: &[u8]) -> Result<Vec<u8>, String> {
    let mut frame = read_frame(request)?;
    let columns = frame.tables.iter_mut().flat_map(|table| &mut table.columns);
    let listed = columns
        .map(|(name, _)| name)
        .find(|name| *name == "sample_ids");
    if let Some(name) = listed {
        *name = "sample".into();
    } else {
        let options = frame.record.to_mut().get_mut("options");
        let options = options.and_then(Value::as_object_mut);
        let (options, names) = options
            .and_then(|options| {
                let names = options.remove("sample_ids")?;
                Some((options, names))
            })
            .ok_or("Give sample_ids")?;
        options.insert("sample".into(), names);
    }
    selected(frame, "places")
}

/// The declared signal, or the signal that Methods detects on the training spectra: the record of
/// the answer. The arrays of the request are the matrices of the sources.
pub fn signal_type(request: &[u8]) -> Result<Vec<u8>, String> {
    let mut frame = read_frame(request)?;
    let arrays = std::mem::take(&mut frame.arrays);
    let src = frame.record["options"]["src"].as_u64().unwrap_or(0) as usize;
    let info = Message::read_from(&in_view(frame, "ask", "signal")?)?;
    let signal = match info["detect"] == true {
        true => {
            let source = arrays.into_iter().nth(src).into_iter().collect();
            let (cells, _) = spectra(&matrices(source, Vec::new())?, &positions(&info)?)?;
            detected(&info, cells.into_iter())?["signal"].take()
        }
        false => info["signal"].clone(),
    };
    Ok(Message::from(signal).write())
}

#[cfg(test)]
#[path = "dataset_read_tests.rs"]
mod tests;

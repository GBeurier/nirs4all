//! The datasets and the rows that Python lends for a call, and the answers with numbers that it
//! reads. Python holds the arrays during the call, and nothing copies them.
use dag_ml_data_core::frame::{Array, Column, Frame, Order, Table};
use dag_ml_data_core::{Codes, Lender, Numbers};
use nirs4all::dataset_read::Given;
use nirs4all::request::Request;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::PyBytes;
use serde_json::{json, Value};

use crate::methods::parse_strict_value;

/// A frame, and the numbers of each of its arrays, in row order.
pub(crate) type FrameOf = (PyBackedBytes, Vec<PyBuffer<f64>>);

/// An array of NumPy that Core reads in place.
struct Lent(PyBuffer<f64>);

// SAFETY: the buffer is held until the lender is dropped, and NumPy does not move an array that has
// a reader. The package never changes the numbers that it lent.
unsafe impl Lender for Lent {
    fn numbers(&self) -> &[f64] {
        // SAFETY: `lent` asked for numbers one after the other, and there is at least one.
        unsafe { std::slice::from_raw_parts(self.0.buf_ptr().cast::<f64>(), self.0.item_count()) }
    }
}

fn refused(why: impl ToString) -> PyErr {
    PyValueError::new_err(why.to_string())
}

fn lent(array: PyBuffer<f64>) -> PyResult<Option<Numbers>> {
    if !array.is_c_contiguous() {
        return Err(refused(
            "An array that is lent has its numbers in row order",
        ));
    }
    Ok(Some(match array.item_count() {
        0 => Numbers::default(),
        _ => Numbers::lent(Lent(array)),
    }))
}

/// One frame with its arrays.
pub(crate) fn given((frame, arrays): &mut FrameOf) -> PyResult<Given<'_>> {
    let arrays = std::mem::take(arrays).into_iter().map(lent);
    let arrays = arrays.collect::<PyResult<Vec<_>>>()?;
    Ok((Frame::read(frame).map_err(refused)?, arrays))
}

/// The request of a call, whose fields name `frames` by their numbers. Python told the warnings of
/// its datasets when it made them.
pub(crate) fn request(text: &str, label: &str, mut frames: Vec<FrameOf>) -> PyResult<Request> {
    let fields = parse_strict_value(text, label)?;
    let frames = frames.iter_mut().map(given).collect::<PyResult<_>>()?;
    let read = Request::of_frames(fields, frames);
    read.map(|(request, _)| request).map_err(refused)
}

/// An answer with its numbers and its names beside it: `{"array": n}` is in the place of each
/// `values`, and `{"column": name}` in that of each `sample_ids`. `copies`, the original row of each
/// copy, becomes the two columns `copy` and `row`.
pub(crate) fn answer<'py>(py: Python<'py>, mut record: Value) -> Bound<'py, PyBytes> {
    let (mut matrices, mut names) = (Vec::new(), Vec::new());
    put_beside(&mut record, &mut matrices, &mut names);
    let arrays = matrices.iter().enumerate();
    let arrays = arrays.map(|(at, (shape, numbers))| Array {
        name: at.to_string().into(),
        shape: shape.to_vec(),
        order: Order::Row,
        numbers: Some(numbers.into()),
    });
    let tables = names.iter().enumerate().map(|(at, names)| Table {
        name: at.to_string().into(),
        rows: names.rows().len(),
        columns: vec![(at.to_string().into(), texts(names))],
        ..Table::default()
    });
    let frame = Frame {
        arrays: arrays.collect(),
        tables: tables.collect(),
        ..Frame::default()
    };
    let frame = Frame {
        record: std::borrow::Cow::Borrowed(&record),
        ..frame
    };
    PyBytes::new(py, &frame.write())
}

fn texts(names: &Codes) -> Column<'_> {
    Column::Text {
        values: names.words().iter().map(|word| (**word).into()).collect(),
        codes: names.rows().into(),
    }
}

fn put_beside(
    value: &mut Value,
    matrices: &mut Vec<([usize; 2], Vec<f64>)>,
    names: &mut Vec<Codes>,
) {
    match value {
        Value::Object(fields) => {
            for (name, field) in fields {
                match name.as_str() {
                    "values" => {
                        if let Some(matrix) = matrix(field) {
                            *field = json!({"array": matrices.len()});
                            matrices.push(matrix);
                        }
                    }
                    "sample_ids" => {
                        if let Some(listed) = field.as_array() {
                            *field = column(names, listed.iter().map(Value::as_str));
                        }
                    }
                    "copies" => {
                        if let Some(rows) = field.as_object() {
                            let copies = column(names, rows.keys().map(Some));
                            let rows = column(names, rows.values().map(Value::as_str));
                            *field = json!({"copy": copies, "row": rows});
                        }
                    }
                    _ => put_beside(field, matrices, names),
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                put_beside(item, matrices, names);
            }
        }
        _ => {}
    }
}

fn column<S: AsRef<str>>(names: &mut Vec<Codes>, cells: impl Iterator<Item = Option<S>>) -> Value {
    names.push(Codes::of(cells));
    json!({"column": (names.len() - 1).to_string()})
}

/// Rows of numbers, where a null is NaN.
fn matrix(rows: &Value) -> Option<([usize; 2], Vec<f64>)> {
    let rows = rows.as_array()?;
    let width = rows
        .first()
        .map_or(Some(0), |row| Some(row.as_array()?.len()))?;
    let mut numbers = Vec::with_capacity(rows.len() * width);
    for row in rows {
        let row = row.as_array()?;
        numbers.extend(row.iter().map(|cell| cell.as_f64().unwrap_or(f64::NAN)));
    }
    (numbers.len() == rows.len() * width).then_some(([rows.len(), width], numbers))
}

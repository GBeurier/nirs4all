//! The command that reads the dataset of a run, and the questions of a host about its rows.
use super::*;
use crate::dataset_read::{dataset_signal, read_request, view_command, EditableView, Files, VIEW};
use dag_ml_data_crate::frame::{Column, Table};
use std::borrow::Cow;

/// The options of a command of this file.
pub(super) fn options(command: &str) -> Option<&'static [&'static str]> {
    match command {
        "dataset-signal" => Some(&["input", "output", "matrix", "methods-library"]),
        "dataset" => Some(&["input", "data", "output", "output-data", "record"]),
        "signal_type" => Some(&["input", "output", "methods-library"]),
        name if view_command(name).is_some() => Some(&["input", "output"]),
        _ => None,
    }
}

pub(super) fn execute(command: &str, values: &Values) -> Result<()> {
    if command == "dataset" {
        return read(values);
    }
    if let Some(path) = values.get("methods-library") {
        crate::methods::configure_methods_runtime_for_source(Path::new(path))?;
    }
    let request = std::fs::read(Path::new(required(values, "input")?))?;
    if command == "dataset-signal" {
        required(values, "methods-library")?;
        let matrix = std::fs::read(Path::new(required(values, "matrix")?))?;
        let info = nirs4all_io_core::dataset::Message::read_from(&request)?;
        return emit_json(values, &dataset_signal(&info, &matrix)?);
    }
    let view = view_command(command).expect("only these commands have options here");
    emit_bytes(values, &view(&request)?)
}

/// Read a dataset from files, or from the frame of a host in `--data`. The answer has a `summary`
/// and the `warnings`. The dataset goes in the file `--output-data`, a frame. `--record` writes it
/// in JSON, and the answer then has the folds and the scans that stand beside this form in a run.
fn read(values: &Values) -> Result<()> {
    let request = match values.get("input") {
        Some(path) => serde_json::from_str(&read_json_transport(Path::new(path))?)?,
        None => json!({}),
    };
    let bytes = match &values.data[..] {
        [] => None,
        [path] => Some(std::fs::read(path)?),
        _ => return Err("the command dataset reads one frame".into()),
    };
    let frame = bytes.as_deref().map(Frame::read).transpose();
    let frame = frame.map_err(|error| error.to_string())?;
    let given = frame.map(|frame| (frame, Vec::new()));
    let read = read_request(request, Files::default(), given)?;
    let mut answer = json!({"summary": read.dataset.summary(), "warnings": read.warnings});
    if let Some(path) = values.get("output-data") {
        let made = read.dataset.frame();
        let mut frame = made.frame();
        if let Some(view) = &read.view {
            add_view(&mut frame, view);
        }
        write_new(Path::new(path), &frame.write())?;
    }
    if let Some(path) = values.get("record") {
        let mut beside = read.dataset.item();
        write_new(
            Path::new(path),
            &serde_json::to_vec(&beside["dataset"].take())?,
        )?;
        let beside = beside.as_object_mut().into_iter().flatten();
        for (name, value) in beside.filter(|(name, _)| *name != "dataset") {
            answer[name] = value.take();
        }
    }
    emit_json(values, &answer)
}

/// Add the rows that the host edits, in the file `view`, and the table `order` with the row of the
/// matrices of each one, when they have another order.
fn add_view(frame: &mut Frame<'_>, editable: &EditableView) {
    let view = editable.view.write();
    frame.files.push((VIEW.into(), Cow::Owned(view)));
    if let Some(order) = &editable.order {
        let rows = order.iter().map(|row| f64::from(*row)).collect::<Vec<_>>();
        frame.tables.push(Table {
            name: "order".into(),
            rows: rows.len(),
            notes: Cow::default(),
            columns: vec![("row".into(), Column::Int(rows.into()))],
        });
    }
}

#[cfg(test)]
#[path = "datasets_tests.rs"]
mod tests;

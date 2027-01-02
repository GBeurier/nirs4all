//! The command that reads the dataset of a run, and the questions of a host about its rows.
use super::*;
use crate::dataset_read::{
    dataset_bytes, dataset_signal, read_request, view_command, EditableView, Files,
};

/// The options of a command of this file.
pub(super) fn options(command: &str) -> Option<&'static [&'static str]> {
    match command {
        "dataset-signal" => Some(&["input", "output", "matrix", "methods-library"]),
        "dataset" => Some(&[
            "input",
            "data",
            "output",
            "output-data",
            "output-view",
            "record",
        ]),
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
/// and the `warnings`. The dataset goes in the file `--output-data`, a frame. `--output-view` writes
/// only what the questions and the edits need of the rows, for a host that has the matrices.
/// `--record` writes the dataset in JSON, and the answer then has the folds and the scans that stand
/// beside this form in a run.
fn read(values: &Values) -> Result<()> {
    let mut request = match values.get("input") {
        Some(path) => serde_json::from_str(&read_json_transport(Path::new(path))?)?,
        None => json!({}),
    };
    if let (true, Some(fields)) = (values.contains_key("output-view"), request.as_object_mut()) {
        fields.insert("editable".into(), true.into());
    }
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
        let bytes = dataset_bytes(&read.dataset, read.view.as_ref());
        write_new(Path::new(path), &bytes)?;
    }
    if let Some(path) = values.get("output-view") {
        let view = match read.view {
            Some(view) => Some(view),
            // Say why nobody can edit these rows.
            None => EditableView::open(&read.dataset)?,
        };
        let rows = view.map(|view| view.frame());
        write_new(Path::new(path), &rows.unwrap_or_default().write())?;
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

#[cfg(test)]
#[path = "datasets_tests.rs"]
mod tests;

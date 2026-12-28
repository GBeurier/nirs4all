//! The command that reads the dataset of a run.
use super::*;
use crate::dataset_read::{read_dataset, summary};

/// The options of a command of this file.
pub(super) fn options(command: &str) -> Option<&'static [&'static str]> {
    match command {
        "dataset-signal" => Some(&["input", "output", "matrix", "methods-library"]),
        "dataset" => Some(&["input", "output", "record"]),
        "signal_type" => Some(&["input", "output", "methods-library"]),
        name if crate::dataset_read::view_command(name).is_some() => Some(&["input", "output"]),
        _ => None,
    }
}

/// The answer has what goes beside `dataset` in a run, `warnings` and a `summary`. The `dataset`
/// is there too, or alone in the file `--record`, for a host that keeps it as text.
pub(super) fn execute(command: &str, values: &BTreeMap<String, OsString>) -> Result<()> {
    let request = read_json_transport(Path::new(required(values, "input")?))?;
    if command == "dataset-signal" {
        crate::methods::configure_methods_runtime_for_source(Path::new(required(
            values,
            "methods-library",
        )?))?;
        let matrix = std::fs::read(Path::new(required(values, "matrix")?))?;
        let answer =
            crate::dataset_read::dataset_signal(&serde_json::from_str(&request)?, &matrix)?;
        return emit_json(values, &answer);
    }
    if let Some(view) = crate::dataset_read::view_command(command) {
        if let Some(path) = values.get("methods-library") {
            crate::methods::configure_methods_runtime_for_source(Path::new(path))?;
        }
        let answer = view(serde_json::from_str(&request)?)?;
        return emit_json(values, &answer);
    }
    let (mut answer, warnings) = read_dataset(serde_json::from_str(&request)?)?;
    answer["summary"] = summary(&answer["dataset"]);
    answer["warnings"] = json!(warnings);
    if let Some(path) = values.get("record") {
        let record = answer
            .as_object_mut()
            .and_then(|item| item.remove("dataset"));
        write_new(Path::new(path), &serde_json::to_vec(&record)?)?;
    }
    emit_json(values, &answer)
}

//! The command that reads the dataset of a run.
use super::*;
use crate::dataset_read::{read_dataset, summary};

/// The options of a command of this file.
pub(super) fn options(command: &str) -> Option<&'static [&'static str]> {
    (command == "dataset-read").then_some(&["input", "output", "record"])
}

/// The answer has what goes beside `dataset` in a run, `warnings` and a `summary`. The `dataset`
/// is there too, or alone in the file `--record`, for a host that keeps it as text.
pub(super) fn execute(values: &BTreeMap<String, OsString>) -> Result<()> {
    let request = read_json_transport(Path::new(required(values, "input")?))?;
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

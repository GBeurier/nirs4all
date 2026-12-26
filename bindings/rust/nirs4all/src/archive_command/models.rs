//! The commands on a model outside its run: the final model of a row, the `.n4a` file of a run
//! or of one fit, its predictions, and its training on new rows.
use super::*;
use crate::n4a_owner_native::{predict_rows, retrain_request, ModelFile};
use crate::read_run::final_model;

/// The options of a command of this file.
pub(super) fn options(command: &str) -> Option<&'static [&'static str]> {
    Some(match command {
        "pipeline-model" => &["input", "output"],
        "model-file" => &["archive", "output"],
        "model-predict" => &["input", "archive", "output", "methods-library", "run-id"],
        "model-retrain" => &[
            "input",
            "archive",
            "destination",
            "output",
            "methods-library",
            "run-id",
        ],
        _ => return None,
    })
}

pub(super) fn execute(command: &str, values: &BTreeMap<String, OsString>) -> Result<()> {
    let budget = N4aMemoryBudget::host_allocator();
    if command == "model-file" {
        // Another file has a reader of its own, which says what is wrong with it.
        let kind = match open_n4a_file(Path::new(required(values, "archive")?), budget) {
            Ok(file) => ModelFile::of(file.manifest()).map(ModelFile::name),
            Err(error @ crate::n4a::N4aError::Memory(_)) => return Err(error.into()),
            Err(_) => None,
        };
        return emit_json(values, &json!({"kind": kind}));
    }
    let input = read_json_transport(Path::new(required(values, "input")?))?;
    let input: Value = serde_json::from_str(&input)?;
    let allowed: &[&str] = match command {
        "pipeline-model" => &["model", "row"],
        "model-predict" => &["dataset", "x", "sample_ids", "metadata"],
        _ => &["model", "dataset", "mode", "new_model"],
    };
    let fields = input.as_object().ok_or("the input is not an object")?;
    if let Some(name) = fields.keys().find(|name| !allowed.contains(&name.as_str())) {
        return Err(format!("the input of {command} has no `{name}`").into());
    }
    if command == "pipeline-model" {
        let row = input.get("row").filter(|row| !row.is_null());
        return emit_json(values, &final_model(&input["model"], row)?);
    }
    let library = Path::new(required(values, "methods-library")?);
    let run_id = text_option(values, "run-id")?;
    let archive = values.get("archive").map(Path::new);
    let archive = archive.map(|path| open_n4a_file(path, budget)?.into_owned(budget));
    let archive = archive.transpose()?;
    if command == "model-predict" {
        let archive = archive.ok_or("model-predict reads the model of --archive")?;
        return emit_json(values, &predict_rows(&archive, &input, library, run_id)?);
    }
    let made = retrain_request(archive.as_ref(), &input, library, run_id)?;
    let path = Path::new(required(values, "destination")?);
    crate::results::publish_archive(&made.container, path)?;
    for warning in &made.warnings {
        eprintln!("{warning}");
    }
    emit_json(values, &json!({"path": path, "warnings": made.warnings}))
}

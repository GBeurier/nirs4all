//! The commands for a person at a terminal: check a recipe or a dataset before a run, and
//! read or change a workspace. Nothing here fits a model.
#[path = "workspace_change.rs"]
mod change;
#[path = "robustness_page.rs"]
pub(crate) mod robustness_page;
use super::*;
use crate::generation::{count_recipe, expand_recipe_json, recipe_warnings};
use crate::native_workspace::{self, CATALOG, SCHEMA};
use crate::written_recipe::document;
use dag_ml_core::lower_nirs4all_compat_pipeline_dsl;
use nirs4all_io_crate as io;
use std::collections::BTreeSet;

/// The number of variants that `recipe-check` reads at most.
const CHECKED_VARIANTS: usize = 1000;

/// The name, the options and the purpose of each command.
const COMMANDS: &[(&str, &[&str], &str)] = &[
    ("help", &["output"], "Show this text"),
    (
        "recipe-check",
        &["input", "output"],
        "Check a recipe in JSON or YAML and count its variants",
    ),
    (
        "recipe-read",
        &["input", "output"],
        "Show a recipe or a step in JSON or YAML as JSON",
    ),
    (
        "recipe-variants",
        &["input", "seed", "count", "output"],
        "List the variants of a recipe, with what each one changes from the first",
    ),
    (
        "dataset-check",
        &["input", "output"],
        "Check a dataset file in JSON or YAML, or a folder, and show how it is read",
    ),
    (
        "dataset-diff",
        &["input", "other", "output"],
        "Compare how two dataset files, or folders, are read",
    ),
    (
        "create_workspace",
        &["workspace", "project-id", "output"],
        "Create an empty workspace",
    ),
    (
        "open_workspace",
        &["workspace", "output"],
        "Read the catalog of a workspace",
    ),
    (
        "import_workspace",
        &["input", "workspace", "output"],
        "Unpack a workspace archive",
    ),
    (
        "workspace-inspect",
        &["workspace", "output"],
        "Show the identity of a workspace and count what it holds",
    ),
    (
        "workspace-runs",
        &[
            "workspace",
            "dataset",
            "project",
            "status",
            "order",
            "output",
        ],
        "List the runs with their best model, the newest first, or the best with `--order best`. \
         `ask` reads their results",
    ),
    (
        "load_workspace_calibrated_result",
        &["workspace", "record-id", "input", "output"],
        "Read a named calibration.",
    ),
    (
        "load_workspace_robustness_report",
        &["workspace", "record-id", "input", "output"],
        "Read a named robustness report.",
    ),
    (
        "save_workspace_calibrated_result",
        &["workspace", "input", "output"],
        "Keep a calibration and return its record id.",
    ),
    (
        "save_workspace_robustness_report",
        &["workspace", "input", "output"],
        "Keep a robustness report and return its record id.",
    ),
    (
        "workspace-records",
        &["workspace", "profile", "output"],
        "List the saved tuning, conformal and robustness results and the other records",
    ),
    (
        "workspace-record",
        &["workspace", "profile", "record-id", "output"],
        "Show one of these records",
    ),
    (
        "robustness_rows",
        &["input", "workspace", "record-id", "format", "output"],
        "Write a robustness report as a page: markdown, html, or json for its rows",
    ),
    (
        "workspace-recipes",
        &["workspace", "category", "tag", "text", "output"],
        "List the named recipes",
    ),
    (
        "workspace-recipe",
        &["workspace", "recipe-id", "output"],
        "Show a named recipe",
    ),
    (
        "workspace-recipe-save",
        &[
            "workspace",
            "recipe-id",
            "input",
            "from-run",
            "category",
            "description",
            "tags",
            "replace",
            "output",
        ],
        "Save a recipe in JSON or YAML, or the recipe of a run, under a name",
    ),
    (
        "workspace-recipe-remove",
        &["workspace", "recipe-id", "output"],
        "Remove a named recipe",
    ),
    (
        "workspace-export-model",
        &["workspace", "run-id", "model", "destination", "output"],
        "Write a model of a run to a new .n4a file: by default the one that predicts",
    ),
    (
        "workspace-import",
        &["workspace", "input", "project", "output"],
        "Add the runs of a folder of results, in a project when one is named",
    ),
    (
        "workspace-remove-run",
        &["workspace", "run-id", "output"],
        "Remove a run and its results",
    ),
    (
        "workspace-remove-predictions",
        &["workspace", "run-id", "models", "dry-run", "output"],
        "Remove the predictions and the files of some models of a run, and keep their scores. \
         `--dry-run true` only counts the bytes",
    ),
    (
        "workspace-merge",
        &["workspace", "input", "dataset", "output"],
        "Copy the entries of another workspace that this one does not have",
    ),
    (
        "workspace-backup",
        &["workspace", "destination", "output"],
        "Copy a workspace to a new folder, without the files of removed runs",
    ),
];

/// Feature-gated commands implemented by the neural archive transport.
const NEURAL_COMMANDS: &[(&str, &[&str], &str)] = &[
    #[cfg(feature = "onnx-linear")]
    (
        "onnx-neural-write",
        &["input", "output"],
        "Pack an admitted ONNX neural graph in a Core V1 archive",
    ),
    #[cfg(feature = "onnx-linear")]
    (
        "onnx-neural-inspect",
        &["input", "output"],
        "Verify an ONNX neural archive without loading a runtime",
    ),
    #[cfg(feature = "onnx-runtime")]
    (
        "onnx-neural-predict",
        &["input", "output"],
        "Predict from an admitted neural archive with ONNX Runtime CPU",
    ),
];

/// Commands of the other modules that a person uses too.
const OTHERS: &[(&str, &str)] = &[
    (
        "dataset",
        "Read files, a folder, a configuration or arrays as the dataset of a run, in the file \
         --output-data. --output-view writes only the rows, without the spectra",
    ),
    (
        "add_metadata",
        "Append named metadata columns for the samples.",
    ),
    ("add_metadata_column", "Add one column of metadata."),
    (
        "add_samples",
        "Append spectra with partition and sample in indexes.",
    ),
    ("add_targets", "Append measured responses in row order."),
    (
        "augment_samples",
        "Append copies of selected rows with new spectra.",
    ),
    (
        "bands",
        "Read band positions in the declared or requested unit.",
    ),
    (
        "dataset_summary",
        "Read counts and declarations of the dataset.",
    ),
    (
        "declare",
        "Set shared declarations such as groups and repetition.",
    ),
    ("get_tag", "Read a tag for selected samples."),
    ("metadata", "Select metadata in sample order."),
    (
        "metadata_numeric",
        "Encode a column using labels or one-hot encoding.",
    ),
    ("remove_tag", "Remove a tag."),
    ("rows", "Select samples and identify their origins."),
    (
        "set_folds",
        "Declare training and validation samples for each fold.",
    ),
    ("set_tag", "Mark samples by id."),
    ("signal_type", "Read or detect the signal type of a source."),
    ("update_metadata", "Replace a column on selected rows."),
    ("x", "Read spectra in sample order."),
    ("x_rows", "Read spectra in the requested sample order."),
    ("y", "Read measured values in sample order."),
    (
        "run",
        "Run a recipe on a dataset. A metric of yours needs its direction beside it, as \
         {\"selection\": {\"metric\": ..., \"direction\": \"minimize\"}}",
    ),
    ("generate", "Combine lists of parameter values"),
    ("generate_variants", "Expand the generators of a value"),
    (
        "expand_recipe",
        "List a page of variants with their choices",
    ),
    (
        "export",
        "Write a trained model to a new .n4a file. --input can choose its parts, as \
         {\"contents\": \"results\"}; without it, the file has the model and no data",
    ),
    (
        "export_model",
        "Write the fitted model alone, as the package of its operator stored it",
    ),
    ("load_model", "Read a trained model"),
    ("trained_on", "Compare training rows"),
    ("training_columns", "Locate the columns used for training"),
    ("scoring_targets", "Apply the learned target cuts"),
    ("change_spectra", "Apply a scenario to spectra"),
    (
        "ask",
        "Ask a question on results: of folders, of .n4a files or of a workspace. A ranking by a \
         metric of yours needs \"descending\", true when the largest value is the best",
    ),
    (
        "save",
        "Copy folders of results, or the runs of a workspace, to a folder, to one file with the \
         suffix .zip, or to a page to read with the suffix .html",
    ),
    (
        "pipeline_columns",
        "Give the number of columns after each step of a recipe, before a run",
    ),
    ("predict", "Predict with a run or a .n4a file"),
    ("retrain", "Fit a run or a .n4a model on new data"),
    (
        "get_keyword_registry",
        "List the words that a recipe can hold",
    ),
    (
        "explain",
        "Explain the predictions of a model by its columns",
    ),
    (
        "transform",
        "Give new rows after the fitted steps of a model",
    ),
    (
        "transfer-choice",
        "Rank the steps that bring the rows of another instrument close",
    ),
    (
        "calibrate",
        "Calibrate a recipe model or predict with intervals",
    ),
    (
        "calibrate_predictions",
        "Calibrate intervals from predictions",
    ),
    ("apply_calibration", "Apply intervals to predictions"),
    (
        "conformal_metrics",
        "Score the intervals of a calibration on measured predictions",
    ),
    ("robustness", "Score a recipe model on perturbed data"),
    ("robustness_report", "Compare predictions on perturbed data"),
    (
        "compare_preprocessings",
        "Compare datasets before and after each preprocessing",
    ),
    ("chart", "Draw a chart of the results of a run"),
    ("inspect_n4a", "Show the content of a .n4a file"),
    ("n4a-read", "Read a member of a .n4a file"),
];

pub(super) fn options(command: &str) -> Option<&'static [&'static str]> {
    let known = COMMANDS.iter().find(|(name, ..)| *name == command);
    known.map(|(_, options, _)| *options)
}

pub(super) fn execute(command: &str, values: &Values) -> Result<()> {
    let result = match command {
        "help" => {
            let usage = text(values, "usage")?.map(str::to_owned);
            return emit_bytes(values, usage.unwrap_or_else(help).as_bytes());
        }
        "recipe-check" => check_recipe(Path::new(required(values, "input")?))?,
        "recipe-read" => document(Path::new(required(values, "input")?))?,
        "recipe-variants" => list_variants(values)?,
        "dataset-check" => check_dataset(Path::new(required(values, "input")?))?,
        "dataset-diff" => {
            let read = |name| check_dataset(Path::new(required(values, name)?));
            let mut differences = Vec::new();
            differ(
                String::new(),
                &read("input")?["dataset"],
                &read("other")?["dataset"],
                &mut differences,
            );
            json!({"same": differences.is_empty(), "differences": differences})
        }
        "robustness_rows" => return robustness_report(values),
        "load_workspace_calibrated_result" | "load_workspace_robustness_report" => {
            let root = Path::new(required(values, "workspace")?);
            let pins = text(values, "input")?
                .map(|path| -> Result<Value> {
                    Ok(serde_json::from_str(&read_json_transport(Path::new(
                        path,
                    ))?)?)
                })
                .transpose()?;
            let profile = match command {
                "load_workspace_calibrated_result" => "conformal",
                _ => "robustness",
            };
            load_result(root, profile, text_option(values, "record-id")?, pins)?
        }
        "save_workspace_calibrated_result" => save_workspace_calibrated_result(
            Path::new(required(values, "workspace")?),
            serde_json::from_str(&read_json_transport(Path::new(required(values, "input")?))?)?,
        )?,
        "save_workspace_robustness_report" => save_workspace_robustness_report(
            Path::new(required(values, "workspace")?),
            serde_json::from_str(&read_json_transport(Path::new(required(values, "input")?))?)?,
        )?,
        "create_workspace" => create_workspace(
            Path::new(required(values, "workspace")?),
            text(values, "project-id")?.unwrap_or("workspace"),
        )?,
        "open_workspace" => open_workspace(Path::new(required(values, "workspace")?))?,
        "import_workspace" => import_workspace(
            Path::new(required(values, "input")?),
            Path::new(required(values, "workspace")?),
        )?,
        _ => {
            let workspace = Workspace::open(Path::new(required(values, "workspace")?))?;
            match command {
                "workspace-inspect" => workspace.inspect(),
                "workspace-runs" => workspace.runs(values)?,
                "workspace-records" => workspace.records(values)?,
                "workspace-record" => workspace.record(values)?,
                _ => workspace.change(command, values)?,
            }
        }
    };
    emit_json(values, &result)
}

fn help() -> String {
    let own = COMMANDS
        .iter()
        .chain(NEURAL_COMMANDS)
        .map(|(name, options, purpose)| {
            let options = options.iter().map(|option| format!(" --{option}"));
            (*name, *purpose, options.collect::<String>())
        });
    let others = OTHERS
        .iter()
        .map(|(name, purpose)| (*name, *purpose, String::new()));
    let mut text = "Usage: <command> --option value ...\n\nThe result is JSON on the standard \
                    output, or in the new file that --output names.\n\n"
        .to_owned();
    let entries: Vec<_> = own.chain(others).collect();
    let width = entries
        .iter()
        .map(|(name, ..)| name.len())
        .max()
        .unwrap_or(0)
        + 2;
    for (name, purpose, options) in entries {
        text += &format!("  {name:<width$}{purpose}\n");
        if !options.is_empty() {
            text += &format!("  {:<width$}{}\n", "", options.trim_start());
        }
    }
    text
}

/// The purpose and the options of one command.
pub(super) fn usage(command: &str, options: &[&str]) -> String {
    let own = COMMANDS
        .iter()
        .chain(NEURAL_COMMANDS)
        .map(|(name, _, purpose)| (name, purpose));
    let mut all = own.chain(OTHERS.iter().map(|(name, purpose)| (name, purpose)));
    let purpose = all.find(|(name, _)| **name == command);
    let purpose = purpose.map_or(String::new(), |(_, purpose)| format!("{purpose}\n\n"));
    let options = options.iter().map(|option| format!(" --{option}"));
    format!(
        "Usage: {command} --option value ...\n\n{purpose}Options:{}\n",
        options.collect::<String>()
    )
}

fn text<'a>(values: &'a Values, key: &str) -> Result<Option<&'a str>> {
    let given = values.contains_key(key);
    given.then(|| text_option(values, key)).transpose()
}

/// The steps of a recipe file.
fn written_steps(path: &Path) -> Result<Value> {
    Ok(crate::written_recipe::steps(&document(path)?)?)
}

/// The first `count` variants, all of them by default.
fn list_variants(values: &Values) -> Result<Value> {
    let number = |key| -> Result<Option<u64>> {
        let given = text(values, key)?.map(|text| {
            let read = text.parse::<u64>();
            read.map_err(|_| format!("--{key} is a whole number, and not `{text}`"))
        });
        Ok(given.transpose()?)
    };
    let steps = written_steps(Path::new(required(values, "input")?))?;
    let request = json!({"template": steps, "recipe": true, "changes": true,
        "random_state": number("seed")?, "stop": number("count")?});
    let mut page: Value = serde_json::from_str(&expand_recipe_json(&request.to_string())?)?;
    let variants = page["variants"].as_array_mut().into_iter().flatten();
    let variants = variants.map(|one| {
        let number = one["index"].as_u64().map(|index| index + 1);
        json!({"variant": number, "changes": one["changes"].take()})
    });
    let variants = variants.collect::<Vec<_>>();
    Ok(
        json!({"total_count": page["total_count"], "first": page["first"], "variants": variants,
        "warnings": page["warnings"]}),
    )
}

fn check_recipe(path: &Path) -> Result<Value> {
    let steps = written_steps(path)?;
    let Some(count) = steps.as_array().map(Vec::len).filter(|count| *count > 0) else {
        return Err("`pipeline` must be a list with at least one step".into());
    };
    let expand = |count: usize| -> Result<Value> {
        let request = json!({"template": steps, "recipe": true, "stop": count});
        Ok(serde_json::from_str(&expand_recipe_json(
            &request.to_string(),
        )?)?)
    };
    // Core replaces a transfer search by the steps that it chooses, before DAG-ML reads them.
    let lowered = |steps: &Value| {
        let read = steps.as_array().into_iter().flatten();
        let read = read.filter(|step| step.get("auto_transfer_preproc").is_none());
        let read = read.collect::<Vec<_>>();
        lower_nirs4all_compat_pipeline_dsl(&json!({"id": "recipe", "pipeline": read}))
    };
    let mut warnings = recipe_warnings(&steps.to_string())?;
    let drawn = expand(0)?["warnings"].take();
    warnings.extend(serde_json::from_value::<Vec<String>>(drawn)?);
    if lowered(&steps).is_err() {
        // Some choices are read only in the variants, as a run reads them.
        let mut expanded = expand(CHECKED_VARIANTS)?;
        let variants = expanded["variants"].as_array_mut().into_iter().flatten();
        let mut refusals = variants.filter_map(|one| lowered(&one["value"]).err());
        if let Some(refusal) = refusals.next() {
            warnings.push(format!(
                "DAG-ML does not read this recipe, so only a package with its own controllers for \
                 these steps can run it: {refusal}"
            ));
        }
    }
    Ok(json!({
        "steps": count, "variants": count_recipe(&steps.to_string(), true)?,
        "warnings": warnings,
    }))
}

fn check_dataset(path: &Path) -> Result<Value> {
    let named = |error: std::io::Error| format!("{}: {error}", path.display());
    let path = std::fs::canonicalize(path).map_err(named)?;
    let mut unknown: Vec<String> = Vec::new();
    let (spec, folder) = if path.is_dir() {
        let folder = path.to_str().ok_or("the folder name must be UTF-8")?;
        io::api::to_spec(&io::api::Input::Path(folder.into()), None, None)?
    } else {
        let folder = path.parent().ok_or("a dataset file is in a folder")?;
        let written = document(&path)?;
        let keys = written
            .as_object()
            .ok_or("a dataset file is a mapping")?
            .keys();
        unknown.extend(
            keys.filter(|key| io::core::spec::normalize::canonical_key(key).is_none())
                .cloned(),
        );
        let spec = io::api::to_spec_beside(&written, folder, None, None)?;
        (spec, folder.to_owned())
    };
    io::core::spec::validate_spec(&spec)?;
    let spec = spec.to_value();
    let mut missing = BTreeSet::new();
    let sources = spec["sources"].as_array().into_iter().flatten();
    let inputs = sources.flat_map(|source| match &source["input"] {
        Value::Array(files) => files.iter().collect(),
        file => vec![file],
    });
    for file in inputs
        .chain([&spec["folds"]["file"]])
        .filter_map(Value::as_str)
    {
        let place = folder.join(file);
        if io::resolve_path(&place.to_string_lossy(), false)?
            .items
            .is_empty()
        {
            missing.insert(file.to_owned());
        }
    }
    Ok(json!({"dataset": spec, "missing_files": missing, "unknown_keys": unknown}))
}

/// Add each place where two JSON documents differ. A missing entry is null.
fn differ(place: String, old: &Value, new: &Value, found: &mut Vec<Value>) {
    match (old, new) {
        _ if old == new => {}
        (Value::Object(first), Value::Object(second)) => {
            let added = second.keys().filter(|key| !first.contains_key(*key));
            for key in first.keys().chain(added) {
                let dot = if place.is_empty() { "" } else { "." };
                differ(format!("{place}{dot}{key}"), &old[key], &new[key], found);
            }
        }
        (Value::Array(first), Value::Array(second)) if first.len() == second.len() => {
            for (index, (old, new)) in first.iter().zip(second).enumerate() {
                differ(format!("{place}[{index}]"), old, new, found);
            }
        }
        _ => found.push(json!({"key": place, "input": old, "other": new})),
    }
}

fn result_profile(kind: &str) -> Result<&'static str> {
    match kind {
        "conformal" => Ok("nirs4all.python.conformal-result.v1"),
        "robustness" => Ok("nirs4all.python.robustness-result.v1"),
        _ => Err(format!("unknown result profile {kind}").into()),
    }
}

/// Read a named calibration.
pub fn load_workspace_calibrated_result(
    workspace_path: &Path,
    conformal_id: &str,
) -> Result<Value> {
    load_result(workspace_path, "conformal", conformal_id, None)
}

/// Read a named robustness report.
pub fn load_workspace_robustness_report(
    workspace_path: &Path,
    robustness_id: &str,
) -> Result<Value> {
    load_result(workspace_path, "robustness", robustness_id, None)
}

/// Keep a calibration and return its record id.
pub fn save_workspace_calibrated_result(workspace_path: &Path, payload: Value) -> Result<Value> {
    save_result(workspace_path, "conformal", payload)
}

/// Keep a robustness report and return its record id.
pub fn save_workspace_robustness_report(workspace_path: &Path, payload: Value) -> Result<Value> {
    save_result(workspace_path, "robustness", payload)
}

fn load_result(root: &Path, kind: &str, id: &str, pins: Option<Value>) -> Result<Value> {
    let profile = result_profile(kind)?;
    let record = call(
        root,
        pins,
        json!({"name":"read_record", "profile":profile, "record_id":id}),
    )?["result"]
        .take();
    let payload = record["payload_json"]
        .as_str()
        .ok_or_else(|| format!("the workspace has no record `{id}` of {profile}"))?;
    let mut payload: Value = serde_json::from_str(payload)?;
    Ok(payload
        .get_mut("result")
        .ok_or("the record has no result")?
        .take())
}

fn save_result(root: &Path, kind: &str, mut payload: Value) -> Result<Value> {
    let profile = result_profile(kind)?;
    let fields = payload
        .as_object_mut()
        .ok_or("give the result in an object")?;
    if !fields.contains_key("result") {
        return Err("give the result to save".into());
    }
    fields.entry("name").or_insert(json!(""));
    fields.entry("metadata").or_insert(json!({}));
    let id = match fields.remove("record_id") {
        None | Some(Value::Null) => {
            let time = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?;
            json!(format!("r-{}-{}", std::process::id(), time.as_nanos()))
        }
        Some(id) => id,
    };
    let pins = fields.remove("workspace");
    let payload = payload.to_string();
    let fingerprint = format!("{:x}", Sha256::digest(&payload));
    if pins.is_none() && !root.join(CATALOG).try_exists()? {
        call(
            root,
            None,
            json!({"name":"create","project_id":"workspace","allow_existing_directory":true}),
        )?;
    }
    let saved = call(
        root,
        pins,
        json!({"name":"append_record", "profile":profile, "record_id":id,
        "payload_json":payload, "fingerprint":fingerprint}),
    )?;
    Ok(json!({"record_id":id,"revision":saved["revision"]}))
}

/// A report of a file, or of a workspace, as a page.
fn robustness_report(values: &Values) -> Result<()> {
    let report = match text(values, "record-id")? {
        Some(id) => {
            load_workspace_robustness_report(Path::new(required(values, "workspace")?), id)?
        }
        None => document(Path::new(required(values, "input")?))?,
    };
    let rows = robustness_page::rows(&report)?;
    match text(values, "format")?.unwrap_or("markdown") {
        "markdown" => emit_bytes(values, robustness_page::markdown(&report, &rows).as_bytes()),
        "html" => emit_bytes(values, robustness_page::html(&report, &rows).as_bytes()),
        "json" => emit_json(values, &json!({"rows": rows})),
        other => Err(format!("--format is markdown, html or json, not {other}").into()),
    }
}

/// Create a project in a new or empty folder.
pub fn create_workspace(path: &Path, project_id: &str) -> Result<Value> {
    if path.join(CATALOG).exists() {
        return Err(format!("{} is already a workspace", path.display()).into());
    }
    call(
        path,
        None,
        json!({"name":"create","project_id":project_id,"allow_existing_directory":true}),
    )
}

/// Read the catalog of a workspace. The operation `verify_objects` checks its files.
pub fn open_workspace(path: &Path) -> Result<Value> {
    call(path, None, json!({"name":"list"}))
}

/// Unpack a project into a new workspace.
pub fn import_workspace(archive: &Path, path: &Path) -> Result<Value> {
    call(
        path,
        None,
        json!({"name":"unpack","archive":std::path::absolute(archive)?}),
    )
}

fn call(root: &Path, pins: Option<Value>, operation: Value) -> Result<Value> {
    let mut request = pins.unwrap_or_else(|| json!({}));
    let fields = request
        .as_object_mut()
        .ok_or("give the workspace revision in an object")?;
    fields.insert("schema".into(), SCHEMA.into());
    fields.insert("operation".into(), operation);
    native_workspace::execute(root, &request.to_string(), None)
}

/// The catalog of a workspace at one revision.
struct Workspace<'a> {
    root: &'a Path,
    revision: i64,
    receipt: Value,
}

impl<'a> Workspace<'a> {
    fn open(root: &'a Path) -> Result<Self> {
        if !root.join(CATALOG).is_file() {
            return Err(format!(
                "{} is no workspace. Create one with create_workspace",
                root.display()
            )
            .into());
        }
        let receipt = call(root, None, json!({"name": "list"}))?;
        let revision = receipt["revision"].as_i64().unwrap_or_default();
        Ok(Self {
            root,
            revision,
            receipt,
        })
    }

    fn read(&self, operation: Value) -> Result<Value> {
        Ok(call(
            self.root,
            Some(json!({"at_revision": self.revision})),
            operation,
        )?["result"]
            .take())
    }

    fn entries(&self, kind: &str) -> impl Iterator<Item = &Value> {
        self.receipt["result"][kind]
            .as_array()
            .into_iter()
            .flatten()
    }

    fn inspect(&self) -> Value {
        let mut result = self.receipt.clone();
        let mut counts = json!({});
        let kinds = [
            "datasets",
            "recipes",
            "runs",
            "failed_runs",
            "predictions",
            "records",
        ];
        for kind in kinds {
            counts[kind] = self.entries(kind).count().into();
        }
        result["result"] = counts;
        result
    }

    fn runs(&self, values: &Values) -> Result<Value> {
        let mut operation = json!({"name": "find_runs"});
        for option in ["dataset", "project", "status", "order"] {
            if let Some(value) = text(values, option)? {
                operation[option] = value.into();
            }
        }
        self.read(operation)
    }

    /// The saved records, with the name and the notes that the user gave them.
    fn records(&self, values: &Values) -> Result<Value> {
        let wanted = text(values, "profile")?;
        let records = self.entries("records");
        let records =
            records.filter(|record| wanted.is_none_or(|wanted| record["profile"] == wanted));
        let described = |record: &Value| {
            let mut record = record.clone();
            let mut saved = self.read(json!({"name": "read_record",
                "profile": record["profile"], "record_id": record["record_id"]}))?;
            let payload = saved["payload_json"].take();
            let mut payload: Value = serde_json::from_str(payload.as_str().unwrap_or("null"))?;
            for name in ["name", "metadata"] {
                record[name] = payload[name].take();
            }
            Ok(record)
        };
        records.map(described).collect()
    }

    fn record(&self, values: &Values) -> Result<Value> {
        let (profile, id) = (
            text_option(values, "profile")?,
            text_option(values, "record-id")?,
        );
        let mut record =
            self.read(json!({"name": "read_record", "profile": profile, "record_id": id}))?;
        let payload = record["payload_json"].as_str();
        let payload =
            payload.ok_or_else(|| format!("the workspace has no record {id} of {profile}"))?;
        // The owner of the profile wrote JSON.
        record["payload"] = serde_json::from_str(payload)?;
        record
            .as_object_mut()
            .expect("a record is an object")
            .remove("payload_json");
        Ok(record)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_workspace::runs::tests as runs;

    fn run(command: &str, given: &[(&str, &Path)]) -> std::result::Result<Value, String> {
        let folder = tempfile::tempdir().unwrap();
        let output = folder.path().join("output.json");
        let mut args = vec![
            OsString::from(command),
            "--output".into(),
            output.clone().into(),
        ];
        for (name, value) in given {
            args.extend([format!("--{name}").into(), value.into()]);
        }
        execute_archive_command(args).map_err(|error| error.to_string())?;
        Ok(serde_json::from_slice(&std::fs::read(output).unwrap()).unwrap())
    }

    #[test]
    fn the_help_names_only_commands_that_exist() {
        let text = help();
        for (name, _) in OTHERS {
            assert!(super::super::options([name.into()]).is_ok(), "{name}");
        }
        assert!(COMMANDS.iter().all(|(name, ..)| text.contains(name)));
        for args in [vec![], vec!["--help".into()], vec!["-h".into()]] {
            assert_eq!(super::super::options(args).unwrap().0, "help");
        }
    }

    #[test]
    fn a_command_tells_its_options_and_makes_the_folder_of_its_output() {
        for command in ["robustness_rows", "workspace-runs", "get_keyword_registry"] {
            let (name, values) = super::super::options([command.into(), "--help".into()]).unwrap();
            assert_eq!(name, "help");
            let usage = values["usage"].to_str().unwrap();
            assert!(usage.starts_with(&format!("Usage: {command}")), "{usage}");
            assert!(usage.contains(" --output"), "{usage}");
        }
        let folder = tempfile::tempdir().unwrap();
        let output = folder.path().join("artifact/new/words.json");
        let command = [
            "get_keyword_registry".into(),
            "--output".into(),
            output.clone().into(),
        ];
        execute_archive_command(command).unwrap();
        let words: Value = serde_json::from_slice(&std::fs::read(output).unwrap()).unwrap();
        assert!(words.as_array().is_some_and(|words| !words.is_empty()));
    }

    #[test]
    fn a_workspace_needs_a_folder_and_leaves_a_file_as_it_was() {
        let folder = tempfile::tempdir().unwrap();
        let place = |name: &str| folder.path().join(name);
        std::fs::write(place("file"), "text").unwrap();
        for root in [place("absent/trial"), place("file")] {
            assert!(run("create_workspace", &[("workspace", &root)]).is_err());
        }
        assert!(!place("absent").exists());
        assert_eq!(std::fs::read_to_string(place("file")).unwrap(), "text");
    }

    #[test]
    fn a_recipe_is_checked_before_a_run() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("recipe.yaml");
        let check = |recipe: &str| {
            std::fs::write(&path, recipe).unwrap();
            run("recipe-check", &[("input", &path)])
        };
        let model = "{model: {class: n4m:models.pls.pls_regression, params: {n_components: 2}}}";
        let scatter = "{_or_: [{class: n4m:preprocessing.scatter.snv}, null]}";
        let report = check(&format!("pipeline: [{scatter}, {model}]")).unwrap();
        let read = run("recipe-read", &[("input", &path)]).unwrap();
        assert_eq!(
            read["pipeline"][1]["model"]["params"],
            json!({"n_components": 2})
        );
        assert_eq!(report, json!({"steps": 2, "variants": 2, "warnings": []}));
        assert_eq!(check(&format!("[{scatter}, {model}]")).unwrap(), report);
        let two = Path::new("2");
        for count in [vec![], vec![("count", two)]] {
            let options = [vec![("input", path.as_path())], count].concat();
            let list = run("recipe-variants", &options).unwrap();
            assert_eq!(
                list["first"],
                json!(["snv", "pls_regression(n_components=2)"])
            );
            assert_eq!(
                list["variants"],
                json!([{"variant": 1, "changes": []}, {"variant": 2, "changes": ["step 1: no step, was snv"]}])
            );
        }
        let report = check(&format!(
            "[{{auto_transfer_preproc: {{top_k: 2}}}}, {model}]"
        ));
        assert_eq!(report.unwrap()["warnings"], json!([]));
        // The variants of a choice of two steps can be run, and a wrong name in a constraint is told.
        let snv = "{class: n4m:preprocessing.scatter.snv}";
        let msc = "{class: n4m:preprocessing.scatter.msc}";
        let both = check(&format!("[{{_or_: [{snv}, {msc}], pick: 2}}, {model}]")).unwrap();
        assert_eq!(both["warnings"], json!([]));
        for rule in ["_mutex_", "_requires_", "_exclude_"] {
            let choice = format!("{{_or_: [a, b], pick: 2, {rule}: [[a, StandardScalr]]}}");
            let nested = format!("[{{branch: {{one: [{choice}]}}}}, {model}]");
            let report = check(&nested).unwrap();
            let warning = report["warnings"][0].as_str().unwrap();
            assert!(
                warning.contains("'StandardScalr' not in choices"),
                "{warning}"
            );
            assert!(warning.contains("Possible members: a, b"), "{warning}");
        }
        for recipe in [
            format!("[{{_or_: [{snv}, {{modell: 1}}]}}, {model}]"),
            format!("[{snv}, {{branch: {{a: [{{modell: 1}}], b: [{snv}]}}}}, {model}]"),
        ] {
            let report = check(&recipe).unwrap();
            let warning = report["warnings"][0].as_str().unwrap();
            assert!(warning.contains("modell"), "{warning}");
        }
        let report = check(&format!("[{{chart_2d: {{}}}}, {model}]")).unwrap();
        let warning = report["warnings"][0].as_str().unwrap();
        assert!(warning.contains("pipeline[0]"), "{warning}");
        for (recipe, reason) in [
            ("pipeline: []", "at least one step"),
            ("name: x", "under `pipeline` or `steps`"),
            ("7", "a recipe is a list of steps"),
            ("[{_range_: [1]}]", "Range array"),
            ("[", "recipe.yaml"),
        ] {
            let error = check(recipe).unwrap_err();
            assert!(error.contains(reason), "{recipe}: {error}");
        }
    }

    #[test]
    fn a_dataset_is_shown_with_its_missing_files() {
        let folder = tempfile::tempdir().unwrap();
        let place = |name: &str| folder.path().join(name);
        std::fs::write(place("Xtrain.csv"), "1100;1200\n1;2\n3;4\n").unwrap();
        std::fs::write(
            place("d.yaml"),
            "train_x: Xtrain.csv\ntrain_y: Ytrain.csv\n",
        )
        .unwrap();
        let report = run("dataset-check", &[("input", &place("d.yaml"))]).unwrap();
        assert_eq!(report["missing_files"], json!(["Ytrain.csv"]));
        assert_eq!(report["dataset"]["sources"].as_array().unwrap().len(), 2);
        std::fs::write(place("Ytrain.csv"), "y\n1\n2\n").unwrap();
        for input in [place("d.yaml"), folder.path().to_owned()] {
            let report = run("dataset-check", &[("input", &input)]).unwrap();
            assert_eq!(report["missing_files"], json!([]), "{input:?}");
        }
        std::fs::write(place("d.yaml"), "train_x: Xtrain.csv\nother: 1\n").unwrap();
        let report = run("dataset-check", &[("input", &place("d.yaml"))]).unwrap();
        assert_eq!(report["unknown_keys"], json!(["other"]));
        std::fs::write(place("d.yaml"), "name: empty\n").unwrap();
        let error = run("dataset-check", &[("input", &place("d.yaml"))]).unwrap_err();
        assert!(error.contains("at least one source"), "{error}");
        assert!(run("dataset-check", &[("input", &place("absent.yaml"))]).is_err());
    }

    #[test]
    fn two_dataset_files_are_compared() {
        let folder = tempfile::tempdir().unwrap();
        let place = |name: &str| folder.path().join(name);
        std::fs::write(place("X.csv"), "1100;1200\n1;2\n3;4\n").unwrap();
        std::fs::write(place("a.yaml"), "train_x: X.csv\nname: a\n").unwrap();
        let other = "train_x: X.csv\nname: a\ntrain_x_params: {delimiter: ';'}\n";
        std::fs::write(place("b.yaml"), other).unwrap();
        let compare = |other: &str| {
            let given = [("input", &*place("a.yaml")), ("other", &*place(other))];
            run("dataset-diff", &given).unwrap()
        };
        assert_eq!(compare("a.yaml"), json!({"same": true, "differences": []}));
        let found = compare("b.yaml");
        assert_eq!(found["same"], false);
        let differences = found["differences"].as_array().unwrap();
        assert_eq!(differences.len(), 1, "{found}");
        let key = differences[0]["key"].as_str().unwrap();
        assert!(key.starts_with("sources[0].params"), "{found}");
        assert_eq!(differences[0]["input"], Value::Null);
    }

    /// Two scenarios with a slice each, two coverages and a name that HTML must escape.
    fn robustness() -> Value {
        let part = |rmse: f64, rows: usize| {
            json!({
                "metrics": [{"target": "a<b", "n_samples": rows, "metrics": {"rmse": rmse, "sep": 0.5}}],
                "conformal": {"guarantee": "active", "results": [
                    {"coverage": 0.8, "unit_coverage": 0.75, "columns": [0],
                        "row_metrics": {"mean_width": 1.5}},
                    {"coverage": 0.9, "unit_coverage": 1.0, "columns": [0]},
                ]},
            })
        };
        let case = |id: Option<&str>, rmse: f64| {
            let mut case = part(rmse, 4);
            case["scenario"] = id.map_or(Value::Null, |id| json!({"id": id}));
            case["slices"] = json!([part(rmse / 2.0, 1)]);
            case["slices"][0]["slice"] = json!({"site": "north|1"});
            case["trained_samples"] = 0.into();
            case
        };
        json!({
            "schema": "nirs4all.robustness.report.v1", "mode": "clean_frozen",
            "slice_by": ["site"], "reference": case(None, 0.25),
            "scenarios": [case(Some("spectral_offset:0.5"), 0.123456789)],
        })
    }

    #[test]
    fn a_robustness_report_is_a_page() {
        let folder = tempfile::tempdir().unwrap();
        let place = |name: &str| folder.path().join(name);
        std::fs::write(place("report.json"), robustness().to_string()).unwrap();
        let page = |format: &str| {
            let output = place(format);
            let mut args = ["robustness_rows", "--format", format]
                .map(OsString::from)
                .to_vec();
            args.extend(["--input".into(), place("report.json").into()]);
            args.extend(["--output".into(), output.clone().into()]);
            execute_archive_command(args).map_err(|error| error.to_string())?;
            std::fs::read_to_string(output).map_err(|error| error.to_string())
        };
        let rows: Value = serde_json::from_str(&page("json").unwrap()).unwrap();
        let rows = &rows["rows"];
        assert_eq!(rows.as_array().unwrap().len(), 8);
        assert_eq!(
            rows[6],
            json!({"scenario": "spectral_offset:0.5", "site": "north|1", "target": "a<b",
                "n_samples": 1, "rmse": 0.0617283945, "sep": 0.5, "coverage": 0.8,
                "observed_coverage": 0.75, "mean_width": 1.5, "guarantee": "active"})
        );
        assert_eq!(rows[1]["mean_width"], Value::Null);
        let text = page("markdown").unwrap();
        let line =
            "| spectral_offset:0.5 | north\\|1 | a<b | 1 | 0.06173 | 0.8 | 0.75 | 1.5 | active |";
        assert!(text.contains(line), "{text}");
        let head =
            "| scenario | site | target | n_samples | rmse | coverage | observed_coverage | \
                    mean_width | guarantee |\n| --- | --- | --- | ---: | ---: |";
        assert!(text.contains(head), "{text}");
        let html = page("html").unwrap();
        assert_eq!(html.matches("<tr>").count(), 9);
        assert!(
            html.contains("<td>a&lt;b</td><td class=\"number\">1</td>"),
            "{html}"
        );

        let root = place("project");
        run("create_workspace", &[("workspace", &root)]).unwrap();
        let payload = json!({"name": "", "metadata": {}, "result": robustness()}).to_string();
        let operation = json!({"name": "append_record", "record_id": "leaves",
            "profile": "nirs4all.python.robustness-result.v1", "fingerprint": "a".repeat(64),
            "payload_json": payload});
        call(&root, None, operation).unwrap();
        let stored = |id: &str| {
            let given = [
                ("workspace", root.as_path()),
                ("record-id", Path::new(id)),
                ("format", Path::new("json")),
            ];
            run("robustness_rows", &given)
        };
        assert_eq!(&stored("leaves").unwrap()["rows"], rows);
        assert!(stored("other").unwrap_err().contains("no record `other`"));
        assert!(page("pdf").unwrap_err().contains("markdown, html or json"));
        std::fs::write(place("report.json"), "{}").unwrap();
        assert!(page("other").unwrap_err().contains("no robustness report"));
    }

    #[test]
    fn the_commands_read_and_change_the_runs_of_a_workspace() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("project");
        let run = |command: &str, options: &[(&str, &str)]| {
            let paths = options
                .iter()
                .map(|(name, value)| (*name, Path::new(*value)));
            let given = [("workspace", root.as_path())].into_iter().chain(paths);
            run(command, &given.collect::<Vec<_>>())
        };
        let missing = run("workspace-runs", &[]).unwrap_err();
        assert!(missing.contains("create_workspace"), "{missing}");
        run("create_workspace", &[]).unwrap();
        assert!(run("create_workspace", &[])
            .unwrap_err()
            .contains("already a workspace"));
        assert_eq!(run("workspace-runs", &[]).unwrap(), json!([]));

        for (id, day, errors) in [("a", 1, [0.25, 1.0]), ("b", 2, [0.5, 0.75])] {
            let store = runs::store(id, "corn", day, &errors);
            let folder = temp.path().join(id);
            crate::run_folder::write(&folder, &runs::files(&store, &["first", "second"])).unwrap();
            run("workspace-import", &[("input", folder.to_str().unwrap())]).unwrap();
        }
        let note = json!({"name": "append_record", "profile": "test.note.v1", "record_id": "one",
            "fingerprint": "a".repeat(64),
            "payload_json": "{\"text\":\"kept\",\"name\":\"May\",\"metadata\":{\"lab\":\"north\"}}"});
        call(&root, None, note).unwrap();
        let inspected = run("workspace-inspect", &[]).unwrap()["result"].take();
        assert_eq!(inspected["runs"], 2);
        assert_eq!(inspected["records"], 1);
        let ids = |options: &[(&str, &str)]| {
            let runs = run("workspace-runs", options).unwrap();
            let runs = runs.as_array().unwrap().iter();
            runs.map(|run| run["run_id"].as_str().unwrap().to_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(&[]), ["b", "a"]);
        assert_eq!(ids(&[("dataset", "corn"), ("order", "best")]), ["a", "b"]);
        assert!(ids(&[("dataset", "absent")]).is_empty());
        assert!(run("workspace-runs", &[("order", "other")]).is_err());

        let ask = |request: Value| {
            let (input, output) = (temp.path().join("question"), temp.path().join("answer"));
            std::fs::write(&input, request.to_string()).unwrap();
            let _ = std::fs::remove_file(&output);
            let args = ["ask".into(), "--input".into(), input.into()];
            let args = args
                .into_iter()
                .chain(["--output".into(), output.clone().into()]);
            execute_archive_command(args).map_err(|error| error.to_string())?;
            let bytes = std::fs::read(output).unwrap();
            dag_ml_results::frame::read_frame(&bytes).map_err(|error| error.to_string())
        };
        let question = json!({"select": [{"op": "top", "n": 1, "each": "run"}],
            "ask": {"what": "table", "columns": ["run", "name", "test.rmse"]}});
        let table = ask(json!({"workspace": root, "question": question})).unwrap();
        let of = |run: &str| {
            let row = runs::cells(&table, "run").iter().position(|own| own == run);
            let row = row.unwrap();
            let score = runs::cells(&table, "test.rmse")[row].as_f64().unwrap();
            (runs::cells(&table, "name")[row].clone(), score)
        };
        assert_eq!(of("a"), (json!("model 0"), 0.25));
        assert_eq!(of("b"), (json!("model 0"), 0.5));
        let predictions = json!({"ask": {"what": "predictions", "partition": "test"}});
        let mut request = json!({"workspace": root, "filter": {"run": "b"},
            "question": predictions});
        assert_eq!(ask(request.clone()).unwrap().tables[0].rows, 8);
        // A reader of the state before the second run.
        request["filter"] = json!({});
        request["pins"] = json!({"at_revision": 1});
        assert_eq!(ask(request.clone()).unwrap().tables[0].rows, 8);
        request["filter"] = json!({"run": "b"});
        assert!(ask(request).unwrap_err().contains("no run `b`"));

        let remove = |dry: &str| {
            let given = [("run-id", "a"), ("models", "a-0, a-1"), ("dry-run", dry)];
            run("workspace-remove-predictions", &given).unwrap()["bytes"].as_u64()
        };
        assert!(remove("true") > Some(0));
        assert_eq!(remove("true"), remove("false"));
        assert_eq!(ids(&[("order", "best")]), ["a", "b"]);
        run("workspace-remove-run", &[("run-id", "a")]).unwrap();
        assert_eq!(ids(&[]), ["b"]);

        let records = run("workspace-records", &[("profile", "test.note.v1")]).unwrap();
        assert_eq!(records[0]["record_id"], "one");
        assert_eq!(records[0]["name"], "May");
        assert_eq!(records[0]["metadata"], json!({"lab": "north"}));
        assert_eq!(
            run("workspace-records", &[("profile", "other")]).unwrap(),
            json!([])
        );
        let named = |id| [("profile", "test.note.v1"), ("record-id", id)];
        let record = run("workspace-record", &named("one")).unwrap();
        assert_eq!(record["payload"]["text"], "kept");
        assert!(run("workspace-record", &named("two"))
            .unwrap_err()
            .contains("no record two"));
    }
}

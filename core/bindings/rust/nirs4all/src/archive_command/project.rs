//! The commands for a person at a terminal: check a recipe or a dataset before a run, and
//! read or change a workspace. Nothing here fits a model.
#[path = "workspace_change.rs"]
mod change;
#[path = "robustness_page.rs"]
pub(crate) mod robustness_page;
use super::*;
use crate::generation::{count_recipe, expand_recipe_json, recipe_warnings};
use crate::native_workspace::{self, CATALOG, SCHEMA};
use crate::results_read::{read_results, ResultsReader};
use crate::written_recipe::document;
use dag_ml_core::lower_nirs4all_compat_pipeline_dsl;
use nirs4all_io_crate as io;
use std::collections::BTreeSet;

type Values = BTreeMap<String, OsString>;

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
    ("open_workspace", &["workspace", "output"], "Open and verify a workspace"),
    ("import_workspace", &["input", "workspace", "output"], "Unpack a workspace archive"),
    (
        "workspace-inspect",
        &["workspace", "output"],
        "Show the identity of a workspace and count what it holds",
    ),
    (
        "workspace-runs",
        &["workspace", "dataset", "output"],
        "List the runs with their name, status, dates, datasets, models and metric",
    ),
    (
        "workspace-best",
        &[
            "workspace",
            "dataset",
            "metric",
            "partition",
            "scope",
            "count",
            "output",
        ],
        "Rank the models of all runs, by default on their cross-validation score",
    ),
    (
        "workspace-predictions",
        &[
            "workspace",
            "run-id",
            "dataset",
            "model",
            "partition",
            "fold",
            "min-score",
            "max-score",
            "output",
        ],
        "List the stored predictions with their scores, or those with a score between two limits",
    ),
    (
        "workspace-statistics",
        &["workspace", "dataset", "partition", "scope", "output"],
        "Count the models of each dataset, with the mean, lowest and highest score",
    ),
    (
        "workspace-searches",
        &["workspace", "dataset", "run-id", "output"],
        "List the parameter searches of the runs with their best parameters, or those of one run with their trials",
    ),
    (
        "workspace-results",
        &["workspace", "input", "output"],
        "Read the results of every finished experiment",
    ),
    ("load_workspace_calibrated_result", &["workspace","record-id","input","output"],"Read a named calibration."),
    ("load_workspace_robustness_report", &["workspace","record-id","input","output"],"Read a named robustness report."),
    ("save_workspace_calibrated_result", &["workspace","input","output"],"Keep a calibration and return its record id."),
    ("save_workspace_robustness_report", &["workspace","input","output"],"Keep a robustness report and return its record id."),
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
        &["workspace", "run-id", "destination", "output"],
        "Write the model of a run to a new .n4a file",
    ),
    (
        "workspace-import",
        &["workspace", "input", "output"],
        "Add a saved run, the folder that save_experiment writes",
    ),
    (
        "workspace-remove-run",
        &["workspace", "run-id", "output"],
        "Remove a run and its results",
    ),
    (
        "workspace-merge",
        &["workspace", "input", "output"],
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
        "Read files, a folder, a configuration or arrays as the dataset of a run",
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
    ("run", "Run a recipe on a dataset"),
    ("generate", "Combine lists of parameter values"),
    ("generate_variants", "Expand the generators of a value"),
    (
        "expand_recipe",
        "List a page of variants with their choices",
    ),
    (
        "run_multimodal",
        "Fit a model for each target across sources",
    ),
    ("export", "Write a trained model"),
    ("load_model", "Read a trained model"),
    ("trained_on", "Compare training rows"),
    ("training_columns", "Locate the columns used for training"),
    ("scoring_targets", "Apply the learned target cuts"),
    ("change_spectra", "Apply a scenario to spectra"),
    ("save_experiment", "Keep a run in a new folder"),
    ("open_experiment", "Read a saved run"),
    (
        "pipeline_columns",
        "Give the number of columns after each step of a recipe, before a run",
    ),
    ("predict", "Predict with a run or a .n4a file"),
    ("retrain", "Fit a run or a .n4a model on new data"),
    ("model", "Give the final model of a row of the results"),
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
    ("robustness", "Score a recipe model on perturbed data"),
    ("robustness_report", "Compare predictions on perturbed data"),
    ("results", "Query, rank or report the results of a run"),
    (
        "compare_preprocessings",
        "Compare datasets before and after each preprocessing",
    ),
    ("chart", "Draw a chart of the results of a run"),
    ("inspect_n4a", "Show the content of a .n4a file"),
    ("n4a-read", "Read a member of a .n4a file"),
    ("n4a-predict", "Predict with a .n4a file"),
    ("n4a-retrain", "Fit the recipe of a .n4a file on new data"),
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
        "load_workspace_calibrated_result"
        | "load_workspace_robustness_report"
        | "workspace-results" => {
            let root = Path::new(required(values, "workspace")?);
            let pins = text(values, "input")?
                .map(|path| -> Result<Value> {
                    Ok(serde_json::from_str(&read_json_transport(Path::new(
                        path,
                    ))?)?)
                })
                .transpose()?;
            if command == "workspace-results" {
                call(root, pins, json!({"name":"query"}))?["result"].take()
            } else {
                let profile = if command == "load_workspace_calibrated_result" {
                    "conformal"
                } else {
                    "robustness"
                };
                load_result(root, profile, text_option(values, "record-id")?, pins)?
            }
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
                "workspace-best" => workspace.best(values)?,
                "workspace-predictions" => workspace.predictions(values)?,
                "workspace-statistics" => workspace.statistics(values)?,
                "workspace-searches" => workspace.searches(values)?,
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

/// Verify the files and read the catalog of a workspace.
pub fn open_workspace(path: &Path) -> Result<Value> {
    call(path, None, json!({"name":"list","verify_objects":true}))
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

/// A run with its results and the rows that the options accept.
type Experiment = (Value, Value, Vec<Value>);

/// The metrics that selected the models of the runs.
fn metrics(experiments: &[Experiment]) -> BTreeSet<String> {
    let rows = experiments.iter().flat_map(|(.., rows)| rows);
    rows.filter_map(|row| Some(row["metric"].as_str()?.to_owned()))
        .collect()
}

/// The best rows by a metric, with the options of the command.
fn top(values: &Values, metric: &str) -> Result<Value> {
    Ok(json!({
        "name": "top", "metric": metric, "filters": {"dataset": text(values, "dataset")?},
        "partition": text(values, "partition")?.unwrap_or("val"),
        "scope": text(values, "scope")?.unwrap_or("cv"),
    }))
}

/// One row for each model that has the metric, in the order of each run.
fn models(experiments: &[Experiment], values: &Values, metric: &str) -> Result<Vec<Value>> {
    let request = top(values, metric)?;
    let mut models = Vec::new();
    let mut refusal = None;
    for (_, results, _) in experiments {
        match read_results(results, &request) {
            Ok(rows) => models.extend(rows),
            // The other runs can have the metric.
            Err(error) => refusal = Some(error),
        }
    }
    match refusal {
        Some(refusal) if models.is_empty() => Err(refusal.into()),
        _ => Ok(models),
    }
}

/// Give each model the test score of its final fit, beside the one of its folds.
fn final_scores(results: &ResultsReader, rows: &mut [Value]) -> Result<()> {
    let request = json!({"name": "query", "filters": {"fold_id": "final", "partition": "test"}});
    let finals = results.read(&request)?;
    for row in rows {
        let mut same = finals.iter().filter(|last| {
            ["run_id", "variant_id", "model_id", "output"]
                .iter()
                .all(|name| row[*name] == last[*name])
        });
        let metric = row["rank_metric"].as_str().unwrap_or_default();
        let score = same
            .next()
            .map(|last| last["scores"]["test"][metric].clone());
        row["final_test_score"] = score.unwrap_or_default();
    }
    Ok(())
}

fn with_run(id: &Value, mut row: Value) -> Value {
    row["run_id"] = id.clone();
    row
}

/// Whether the score of the rows that were predicted, with the metric that selected the model, is
/// between the limits. A row without a score is between no limits.
fn within(row: &Value, low: Option<f64>, high: Option<f64>) -> bool {
    if low.is_none() && high.is_none() {
        return true;
    }
    let partition = row["partition"].as_str().unwrap_or_default();
    let score = row[format!("{partition}_score")].as_f64();
    score.is_some_and(|score| {
        low.is_none_or(|low| score >= low) && high.is_none_or(|high| score <= high)
    })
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
            native_workspace::refuse_old_workspace(root)
                .map_err(|error| format!("{}: {error}", root.display()))?;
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

    /// The rows of each experiment that the options accept. `arrays` reads its predictions too.
    fn experiments(
        &self,
        values: &Values,
        filters: Value,
        arrays: bool,
    ) -> Result<Vec<Experiment>> {
        let mut filters = filters;
        filters["dataset"] = json!(text(values, "dataset")?);
        let wanted = text(values, "run-id")?;
        let mut experiments = Vec::new();
        for run in self.entries("runs") {
            let id = &run["run_id"];
            let experiment = run["profile"] == crate::results::SCHEMA;
            if !experiment || wanted.is_some_and(|wanted| id != wanted) {
                continue;
            }
            let results = self.read(json!({"name": "query", "run_id": id, "arrays": arrays}))?;
            let rows = read_results(&results, &json!({"name": "query", "filters": filters}))?;
            if !rows.is_empty() {
                experiments.push((id.clone(), results, rows));
            }
        }
        Ok(experiments)
    }

    fn runs(&self, values: &Values) -> Result<Value> {
        self.read(json!({"name": "find_runs", "dataset": text(values, "dataset")?}))
    }

    fn best(&self, values: &Values) -> Result<Value> {
        let count: usize = match text(values, "count")? {
            Some(count) => count
                .parse()
                .ok()
                .filter(|count| *count > 0)
                .ok_or("--count must be a positive number")?,
            None => 10,
        };
        // The predictions say which rows the runs share, and give the scores that no run stores.
        let experiments = self.experiments(values, json!({}), true)?;
        let used = metrics(&experiments);
        let metric = match (text(values, "metric")?, used.first()) {
            (Some(metric), _) => metric,
            (None, None) => return Ok(json!([])),
            (None, Some(metric)) if used.len() == 1 => metric,
            _ => {
                let used = used.into_iter().collect::<Vec<_>>().join(", ");
                return Err(
                    format!("the runs use the metrics {used}: name one with --metric").into(),
                );
            }
        };
        let results = ResultsReader::over(experiments.iter().map(|(_, results, _)| results))?;
        let mut request = top(values, metric)?;
        // Scores of different datasets are not on the same scale.
        request["group_by"] = json!(["dataset"]);
        request["n"] = count.into();
        let mut ranked = results.read(&request)?;
        if request["scope"] == "cv" {
            final_scores(&results, &mut ranked)?;
        }
        Ok(ranked.into())
    }

    fn statistics(&self, values: &Values) -> Result<Value> {
        let experiments = self.experiments(values, json!({}), false)?;
        let mut statistics = Vec::new();
        for metric in metrics(&experiments) {
            let mut scores = BTreeMap::<String, Vec<f64>>::new();
            for row in models(&experiments, values, &metric)? {
                let dataset = row["dataset"].as_str().unwrap_or_default();
                scores
                    .entry(dataset.into())
                    .or_default()
                    .extend(row["rank_score"].as_f64());
            }
            statistics.extend(scores.into_iter().map(|(dataset, scores)| {
                json!({
                    "dataset": dataset, "metric": metric, "models": scores.len(),
                    "mean": scores.iter().sum::<f64>() / scores.len() as f64,
                    "min": scores.iter().copied().fold(f64::INFINITY, f64::min),
                    "max": scores.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                })
            }));
        }
        Ok(statistics.into())
    }

    fn predictions(&self, values: &Values) -> Result<Value> {
        let filters = json!({
            "model_name": text(values, "model")?, "partition": text(values, "partition")?,
            "fold_id": text(values, "fold")?,
        });
        let limit = |name: &str| -> Result<Option<f64>> {
            let limit = text(values, name)?.map(str::parse).transpose();
            Ok(limit.map_err(|_| format!("--{name} must be a number"))?)
        };
        let (low, high) = (limit("min-score")?, limit("max-score")?);
        let experiments = self.experiments(values, filters, false)?.into_iter();
        let rows = experiments
            .flat_map(|(id, _, rows)| rows.into_iter().map(move |row| with_run(&id, row)))
            .filter(|row| within(row, low, high));
        Ok(rows.collect())
    }

    /// The searches of the runs. Without `run-id`, `trials` is the number of trials.
    fn searches(&self, values: &Values) -> Result<Value> {
        let one_run = values.contains_key("run-id");
        let mut found = Vec::new();
        for (id, results, _) in self.experiments(values, json!({}), false)? {
            let searches = results["manifest"]["run"]["searches"].as_array();
            for mut search in searches.into_iter().flatten().cloned() {
                if let Some(trials) = search["trials"].as_array().filter(|_| !one_run) {
                    search["trials"] = trials.len().into();
                }
                found.push(with_run(&id, search));
            }
        }
        Ok(found.into())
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
    use crate::run_result::tests as fitted;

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
        for command in ["robustness_rows", "workspace-best", "get_keyword_registry"] {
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
    fn a_missing_score_is_between_no_limits() {
        let row = |score: Value| json!({"partition": "val", "val_score": score, "test_score": 5});
        assert!(within(&row(json!(0.0)), Some(0.0), None));
        assert!(!within(&row(Value::Null), Some(0.0), None));
        assert!(!within(&row(Value::Null), None, Some(1.0)));
        assert!(within(&row(Value::Null), None, None));
    }

    /// A classifier of high targets, and one of labels that the spectra do not explain.
    #[test]
    fn the_highest_balanced_accuracy_of_all_runs_is_the_best() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("project");
        run("create_workspace", &[("workspace", &root)]).unwrap();
        let mut data = fitted::data();
        let y = fitted::numbers(&data["dataset"]["y"]["values"]);
        data["dataset"]["y"]["dtype"] = json!("int64");
        data["dataset"]["task_type"] = json!("classification");
        let model = json!([{"model": {"class": "n4m:models.classification.pls_logistic",
            "params": {"n_components": 1}}}]);
        let high = y.iter().map(|y| i32::from(*y > 1.0)).collect::<Vec<_>>();
        let mixed = (0..y.len()).map(|row| (row / 2 % 2) as i32).collect();
        let mut scores = Vec::new();
        for (name, labels) in [("run:weak", mixed), ("run:good", high)] {
            data["dataset"]["y"]["values"] = json!(labels);
            let record = fitted::run_as(name, model.clone(), &data);
            let folder = temp.path().join(name.replace(':', "-"));
            crate::results::save_run(&record, &folder).unwrap();
            call(
                &root,
                None,
                json!({"name": "import_experiment", "artifact": folder}),
            )
            .unwrap();
            let best = read_results(&record["results"], &json!({"name": "best"})).unwrap();
            scores.push(best[0]["cv"]["val_score"].as_f64().unwrap());
        }
        assert!(scores[0] < scores[1], "{scores:?}");
        let ranked = run("workspace-best", &[("workspace", &root)]).unwrap();
        assert_eq!(ranked[0]["metric"], "balanced_accuracy");
        assert_eq!(ranked[0]["run_id"], "run:good");
        assert_eq!(ranked[0]["rank_score"], json!(scores[1]));
        assert_eq!(ranked[1]["run_id"], "run:weak");
        // The command has the rule of `top` for all the runs together.
        let notice = ranked[0]["rank_notice"].as_str().unwrap();
        assert!(notice.contains("have other true values"), "{notice}");
    }

    #[test]
    fn the_searches_of_the_runs_are_listed() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("project");
        run("create_workspace", &[("workspace", &root)]).unwrap();
        let ridge = json!({"model": {"class": "n4m:models.regularized.ridge"}, "finetune_params":
            {"engine": "n4m", "n_trials": 2, "sampler": "grid", "model_params": {"alpha": [0.1, 100.0]}}});
        let record = fitted::run(json!([ridge]), &fitted::data());
        let folder = temp.path().join("experiment");
        crate::results::save_run(&record, &folder).unwrap();
        call(
            &root,
            None,
            json!({"name": "import_experiment", "artifact": folder}),
        )
        .unwrap();
        let known = record["results"]["manifest"]["run"]["searches"]
            .as_array()
            .unwrap();
        assert!(!known.is_empty());
        let given = [("workspace", root.as_path())];
        let listed = run("workspace-searches", &given).unwrap();
        assert_eq!(listed.as_array().unwrap().len(), known.len());
        assert_eq!(listed[0]["params"], known[0]["params"]);
        assert_eq!(listed[0]["trials"], 2);
        let id = record["results"]["manifest"]["run_id"].as_str().unwrap();
        let one = [given[0], ("run-id", Path::new(id))];
        let shown = run("workspace-searches", &one).unwrap();
        assert_eq!(shown[0]["run_id"], id);
        assert_eq!(shown[0]["trials"], known[0]["trials"]);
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
    fn the_commands_read_the_runs_of_a_workspace() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let experiment = temp.path().join("experiment");
        let record = fitted::run(fitted::ridges(), &fitted::data());
        crate::results::save_run(&record, &experiment).unwrap();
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
        let old = temp.path().join("old");
        std::fs::create_dir(&old).unwrap();
        std::fs::write(old.join("store.sqlite"), "runs").unwrap();
        let refused = super::Workspace::open(&old).err().unwrap().to_string();
        assert!(
            refused.contains("1.10 or an earlier version wrote it"),
            "{refused}"
        );
        assert_eq!(std::fs::read_dir(&old).unwrap().count(), 1);
        run("create_workspace", &[]).unwrap();
        assert!(run("create_workspace", &[])
            .unwrap_err()
            .contains("already a workspace"));
        assert_eq!(run("workspace-best", &[]).unwrap(), json!([]));
        for operation in [
            json!({"name": "import_experiment", "artifact": experiment}),
            json!({"name": "append_record", "profile": "test.note.v1", "record_id": "one",
                "fingerprint": "a".repeat(64), "payload_json": "{\"text\":\"kept\",\"name\":\"May\",\"metadata\":{\"lab\":\"north\"}}"}),
        ] {
            let request = json!({"schema": "nirs4all.native-workspace.v1", "operation": operation});
            native_workspace::execute(&root, &request.to_string(), None).unwrap();
        }
        let inspected = run("workspace-inspect", &[]).unwrap()["result"].take();
        assert_eq!(inspected["runs"], 1);
        assert_eq!(inspected["records"], 1);
        let runs = run("workspace-runs", &[]).unwrap();
        assert_eq!(runs[0]["run_id"], "run:result-test");
        assert_eq!(runs[0]["variants"], 2);
        assert_eq!(
            run("workspace-runs", &[("dataset", "absent")]).unwrap(),
            json!([])
        );

        let best = run("workspace-best", &[]).unwrap();
        let best = best.as_array().unwrap();
        let score = |row: &Value| row["rank_score"].as_f64().unwrap();
        assert_eq!(best.len(), 2);
        assert!(score(&best[0]) <= score(&best[1]));
        assert_eq!(best[0]["variant_id"], runs[0]["selected_variant"]);
        assert_eq!(best[0]["run_id"], runs[0]["run_id"]);
        // The final fit of the best model reads the test rows once. The folds have their mean.
        let request = json!({"name": "query", "filters": {"fold_id": "final"}, "arrays": true});
        let finals = read_results(&record["results"], &request).unwrap();
        let tested = finals
            .iter()
            .find(|row| row["partition"] == "test")
            .unwrap();
        let expected = fitted::rmse(tested);
        assert!((best[0]["final_test_score"].as_f64().unwrap() - expected).abs() < 1e-12);
        assert_ne!(best[0]["final_test_score"], best[0]["test_score"]);
        assert!(best[1]["final_test_score"].is_null());
        let first = run("workspace-best", &[("count", "1"), ("metric", "rmse")]).unwrap();
        assert_eq!(first[0]["variant_id"], best[0]["variant_id"]);
        assert_eq!(first[0]["rank_score"], best[0]["rank_score"]);
        assert!(first[0]["scores"]["val"]["rpd"].is_number());
        for (option, value) in [("count", "0"), ("metric", "accuracy"), ("scope", "other")] {
            assert!(
                run("workspace-best", &[(option, value)]).is_err(),
                "{option}"
            );
        }
        let statistics = run("workspace-statistics", &[]).unwrap();
        assert_eq!(statistics[0]["models"], 2);
        assert_eq!(statistics[0]["min"], best[0]["rank_score"]);
        assert_eq!(
            statistics[0]["mean"],
            (score(&best[0]) + score(&best[1])) / 2.0
        );

        let shown = run("workspace-predictions", &[("partition", "val")]).unwrap();
        let request = json!({"name": "query", "filters": {"partition": "val"}});
        let rows = read_results(&record["results"], &request).unwrap();
        assert_eq!(shown.as_array().unwrap().len(), rows.len());
        assert_eq!(shown[0]["val_score"], rows[0]["val_score"]);
        assert!(shown[0].get("y_pred").is_none());

        let scores = Vec::from_iter(rows.iter().filter_map(|row| row["val_score"].as_f64()));
        let limit = scores[0];
        for (option, count) in [
            (
                "min-score",
                scores.iter().filter(|score| **score >= limit).count(),
            ),
            (
                "max-score",
                scores.iter().filter(|score| **score <= limit).count(),
            ),
        ] {
            let given = [("partition", "val"), (option, &limit.to_string())];
            let shown = run("workspace-predictions", &given).unwrap();
            assert_eq!(shown.as_array().unwrap().len(), count);
            assert!((1..rows.len()).contains(&count), "{option}: {count}");
        }
        let error = run("workspace-predictions", &[("min-score", "low")]).unwrap_err();
        assert!(error.contains("--min-score must be a number"), "{error}");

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

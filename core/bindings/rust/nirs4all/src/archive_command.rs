//! Native archive transport for hosts that do not embed the Rust aggregate.
//!
//! Core validates the container and passes the original package bytes to DAG-ML.
//! DAG-ML owns package validation, process callbacks, hydration and replay.
//! IO constructs datasets. Pipeline commands run the supplied recipe.

use std::collections::BTreeMap;
use std::error::Error;
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::n4a::{parse_n4a_manifest, N4aMemoryBudget};
use crate::n4a_file::{
    open_n4a_file, write_n4a_stage, N4aFile, N4aStreamBase, N4aStreamInput, N4aStreamRequest,
};
use crate::n4a_owner_portable::n4a_container_view;
use crate::pipeline_robustness::{change_spectra, changed_datasets, robustness, robustness_report};
use crate::request::Request;
use dag_ml_data_crate::frame::Frame;
use nirs4all_io_core::dataset::CheckedDataset;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

#[cfg(not(target_arch = "wasm32"))]
mod datasets;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod models;
#[cfg(all(not(target_arch = "wasm32"), feature = "onnx-linear"))]
mod onnx_neural;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod project;
#[cfg(not(target_arch = "wasm32"))]
mod results;
mod roles;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The options of a command. `--data` comes once for each dataset that the input names.
#[derive(Debug, Default)]
struct Values {
    named: BTreeMap<String, OsString>,
    data: Vec<PathBuf>,
}

impl std::ops::Deref for Values {
    type Target = BTreeMap<String, OsString>;

    fn deref(&self) -> &Self::Target {
        &self.named
    }
}

fn options(args: impl IntoIterator<Item = OsString>) -> Result<(String, Values)> {
    let mut args = args.into_iter();
    let command = args.next().unwrap_or("help".into());
    let mut command = command.into_string().map_err(|_| "command must be UTF-8")?;
    if matches!(command.as_str(), "--help" | "-h") {
        command = "help".into();
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(allowed) = project::options(&command)
        .or_else(|| models::options(&command))
        .or_else(|| results::options(&command))
        .or_else(|| datasets::options(&command))
    {
        return named_values(command, allowed, args);
    }
    #[cfg(all(not(target_arch = "wasm32"), feature = "onnx-linear"))]
    if onnx_neural::supports(&command) {
        return named_values(command, &["input", "output"], args);
    }
    let allowed: &[&str] = match command.as_str() {
        "workspace" => &["workspace", "input", "data", "output", "methods-library"],
        "chart" => &[
            "input",
            "data",
            "output",
            "format",
            "methods-library",
            "destination",
        ],
        "publish-directory" => &["input", "destination", "output"],
        "workspace-capabilities" => &["output"],
        "numerical-procedure-run"
        | "role-fit"
        | "diagnostics"
        | "compare_preprocessings"
        | "role-select"
        | "role-apply"
        | "methods-manifest" => &["input", "output", "methods-library"],
        "procedure-charts-run" => &[
            "input",
            "recipe",
            "matrix",
            "training-envelope",
            "methods-library",
            "methods-library-sha256",
            "output",
        ],
        "generate" | "generate_variants" | "expand_recipe" => &["input", "output"],
        "get_keyword_registry" => &["output"],
        "robustness" => &[
            "input",
            "data",
            "archive",
            "model",
            "methods-library",
            "run-id",
            "output",
            "memory-budget-bytes",
        ],
        "training_columns" => &["input", "data", "archive", "model", "output"],
        "scoring_targets" | "prediction-names" | "explanation-summary" => &["input", "output"],
        "robustness_report" => &["input", "data", "methods-library", "output"],
        "change_spectra" => &["input", "data", "methods-library", "output-data", "output"],
        "calibrate" => &[
            "input",
            "data",
            "archive",
            "model",
            "destination",
            "methods-library",
            "run-id",
            "output",
            "memory-budget-bytes",
        ],
        "apply_calibration" => &["input", "archive", "output", "memory-budget-bytes"],
        "calibrate_predictions" => &[
            "input",
            "archive",
            "destination",
            "output",
            "memory-budget-bytes",
        ],
        "pipeline_columns" => &["input", "data", "output", "source-id", "methods-library"],
        "transfer-choice" => &["input", "data", "output", "methods-library"],
        // Canonical V1 `.n4a` operations. None of them accepts a recipe on
        // retrain, a phase, an adapter or a controller: owners decide.
        "inspect_n4a" => &[
            "archive",
            "expected-archive-sha256",
            "output",
            "memory-budget-bytes",
        ],
        "n4a-write" => &[
            "manifest",
            "members",
            "destination",
            "archive",
            "expected-archive-sha256",
            "output",
            "memory-budget-bytes",
        ],
        "n4a-read" => &[
            "archive",
            "expected-archive-sha256",
            "member",
            "artifact",
            "directory",
            "output",
            "memory-budget-bytes",
        ],
        _ => return Err(format!("unknown archive command: {command}; `help` lists them").into()),
    };
    named_values(command, allowed, args)
}

fn named_values(
    command: String,
    allowed: &[&str],
    mut args: impl Iterator<Item = OsString>,
) -> Result<(String, Values)> {
    let mut values = Values::default();
    while let Some(key) = args.next() {
        let key = key
            .into_string()
            .map_err(|_| "option names must be UTF-8")?;
        if ["--help", "-h"].contains(&key.as_str()) {
            let usage = project::usage(&command, allowed);
            values.named = [("usage".into(), usage.into())].into();
            return Ok(("help".into(), values));
        }
        let key = key.strip_prefix("--").ok_or_else(|| {
            format!("expected a named --option, not `{key}`; `help` lists the commands")
        })?;
        if !allowed.contains(&key) {
            return Err(format!("unsupported {command} option: --{key}").into());
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for --{key}"))?;
        // An empty name reads every source.
        let every_source =
            matches!(command.as_str(), "run" | "pipeline_columns") && key == "source-id";
        let refused = value.is_empty() && !every_source;
        if key == "data" && !refused {
            values.data.push(value.into());
        } else if refused || values.named.insert(key.to_owned(), value).is_some() {
            return Err(format!("empty or duplicate --{key}").into());
        }
    }
    Ok((command, values))
}

/// What follows a run. `--progress stderr` writes one line for each finished task,
/// `nirs4all-task` and a JSON object. `--trials stderr` writes one line with all the finished
/// trials of a search after each new one, `nirs4all-trials` and a JSON object. The run stops
/// when the file of `--stop` exists.
fn follower(values: &BTreeMap<String, OsString>) -> Result<Option<crate::runs::RunWatcher>> {
    use std::sync::Arc;
    fn line(word: &str, told: &impl serde::Serialize) {
        if let Ok(told) = serde_json::to_string(told) {
            // A caller that no longer reads the lines still wants the result.
            let _ = writeln!(std::io::stderr(), "{word} {told}");
        }
    }
    let written = |option: &str| match values.get(option) {
        Some(place) if place == "stderr" => Ok(true),
        Some(_) => Err(format!("--{option} takes `stderr`")),
        None => Ok(false),
    };
    let (tasks, trials) = (written("progress")?, written("trials")?);
    let stop = values.get("stop").map(std::path::PathBuf::from);
    if !tasks && !trials && stop.is_none() {
        return Ok(None);
    }
    Ok(Some(crate::runs::RunWatcher {
        on_task: Arc::new(move |event| {
            if tasks {
                line("nirs4all-task", event);
            }
        }),
        on_trial: Arc::new(move |found| {
            if trials {
                line("nirs4all-trials", found);
            }
        }),
        stop: Arc::new(move || stop.as_ref().is_some_and(|file| file.exists())),
    }))
}

fn required<'a>(values: &'a BTreeMap<String, OsString>, key: &str) -> Result<&'a OsString> {
    values.get(key).ok_or_else(|| {
        let advice = match key {
            "methods-library" => {
                ", the path of the library of Methods: `python -c \"import n4m; print(n4m.library_path())\"` prints it"
            }
            _ => "",
        };
        format!("missing --{key}{advice}").into()
    })
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut output = OpenOptions::new().write(true).create_new(true).open(path)?;
    if let Err(error) = output.write_all(bytes).and_then(|()| output.flush()) {
        drop(output);
        let _ = std::fs::remove_file(path);
        return Err(error.into());
    }
    Ok(())
}

/// The file of an exported model: `model_v1.2` is `model_v1.2.n4a`. The suffix of another
/// format is refused, as the file would not hold what its name says.
fn model_file(path: &Path) -> Result<PathBuf> {
    let name = path.file_name().and_then(|name| name.to_str());
    let name = name.ok_or("the destination of an export must name a file")?;
    if name.ends_with(".n4a") {
        return Ok(path.to_owned());
    }
    for suffix in [".n4a.py", ".pkl", ".pickle", ".joblib", ".onnx"] {
        if let Some(stem) = name.strip_suffix(suffix) {
            return Err(format!(
                "an exported model is a `.n4a` file, and not a `{suffix}` file: write '{stem}.n4a'"
            )
            .into());
        }
    }
    Ok(path.with_file_name(format!("{name}.n4a")))
}

fn new_destination(path: &Path) -> Result<PathBuf> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => return Err(format!("training output already exists: {}", path.display()).into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
        Err(error) => return Err(error.into()),
    }
    let parent = path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = std::fs::canonicalize(parent)?;
    let filename = path
        .file_name()
        .ok_or("training destination must name a new file or directory")?;
    // Probe writability before native training. The temporary file is removed
    // without reserving or publishing any caller destination.
    tempfile::NamedTempFile::new_in(&parent)?.close()?;
    Ok(parent.join(filename))
}

/// The dataset of a file that [`CheckedDataset::frame`] wrote, or that a host declares.
fn read_data(path: &Path) -> Result<CheckedDataset> {
    let named = |error: &dyn std::fmt::Display| format!("{}: {error}", path.display());
    let bytes = std::fs::read(path).map_err(|error| named(&error))?;
    let frame = Frame::read(&bytes).map_err(|error| named(&error))?;
    let built = crate::dataset_read::dataset_of_frame((frame, Vec::new()))?;
    for warning in &built.warnings {
        eprintln!("{warning}");
    }
    Ok(built.dataset.check()?)
}

/// Read the field `name` when it names the files of a dataset, or holds a configuration. The folds
/// and the scans that the request declares replace those of the files.
fn read_named_dataset(fields: &mut Value, name: &str) -> Result<Option<CheckedDataset>> {
    let named = |given: &Value| match given {
        Value::String(_) => true,
        Value::Array(files) => !files.is_empty() && files.iter().all(Value::is_string),
        Value::Object(own) => !["schema", "frame", "dataset"]
            .iter()
            .any(|name| own.contains_key(*name)),
        _ => false,
    };
    let Some(fields) = fields.as_object_mut() else {
        return Ok(None);
    };
    let Some(given) = fields.get_mut(name).filter(|given| named(given)) else {
        return Ok(None);
    };
    let input = given.take();
    let own = ["folds", "repetition", "aggregate"];
    let own = own.into_iter().filter_map(|name| {
        let value = fields.remove(name).filter(|value| !value.is_null());
        value.map(|value| (name.to_owned(), value))
    });
    let (dataset, warnings) = crate::dataset_read::read_named(input, own.collect())?;
    for warning in warnings {
        eprintln!("{warning}");
    }
    Ok(Some(dataset))
}

/// The fields of `--input` with the datasets of `--data`, which they name by their numbers as
/// `{"frame": 0}`. The field `name` can also name files.
fn request_with(command: &str, values: &Values, name: &str) -> Result<Request> {
    let text = read_json_transport(Path::new(required(values, "input")?))?;
    let mut fields: Value = serde_json::from_str(&text)
        .map_err(|error| format!("--input of `{command}` is a JSON file: {error}"))?;
    let datasets = values.data.iter().map(|path| read_data(path));
    let mut datasets = datasets.collect::<Result<Vec<_>>>()?;
    if let Some(read) = read_named_dataset(&mut fields, name)? {
        fields[name] = json!({"frame": datasets.len()});
        datasets.push(read);
    }
    Ok(Request::new(fields, datasets)?)
}

fn request(command: &str, values: &Values) -> Result<Request> {
    request_with(command, values, "dataset")
}

fn read_json_transport(path: &Path) -> Result<String> {
    Ok(std::fs::read_to_string(path)?)
}

fn execute(command: &str, values: &Values) -> Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    if project::options(command).is_some() {
        return project::execute(command, values);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if datasets::options(command).is_some() {
        return datasets::execute(command, values);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if models::options(command).is_some() {
        return models::execute(command, values);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if results::options(command).is_some() {
        return results::execute(command, values);
    }
    #[cfg(all(not(target_arch = "wasm32"), feature = "onnx-linear"))]
    if onnx_neural::supports(command) {
        return onnx_neural::execute(command, values);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if command == "workspace-capabilities" {
        return emit_json(values, &crate::native_workspace::describe());
    }
    #[cfg(not(target_arch = "wasm32"))]
    if command == "workspace" {
        let response = crate::native_workspace::execute_request(
            Path::new(required(values, "workspace")?),
            request(command, values)?,
            values.get("methods-library").map(Path::new),
        )?;
        return emit_json(values, &response);
    }
    if command == "inspect_n4a" || command.starts_with("n4a-") {
        return n4a_command(command, values);
    }
    if command == "publish-directory" {
        let source = Path::new(required(values, "input")?);
        let target = Path::new(required(values, "destination")?);
        // Finish the transport response before making the export visible.
        emit_json(values, &json!({"published": target}))?;
        crate::publish_directory_noreplace(source, target)?;
        return Ok(());
    }
    if matches!(
        command,
        "role-fit" | "role-select" | "role-apply" | "methods-manifest" | "diagnostics"
    ) {
        crate::methods::configure_methods_runtime_for_source(Path::new(required(
            values,
            "methods-library",
        )?))?;
        let input = if command == "methods-manifest" {
            String::new()
        } else {
            read_json_transport(Path::new(required(values, "input")?))?
        };
        if command == "diagnostics" {
            return emit_json(
                values,
                &crate::diagnostics::diagnostics(&serde_json::from_str(&input)?)?,
            );
        }
        return emit_json(values, &roles::run(command, &input)?);
    }
    if command == "numerical-procedure-run" {
        let library = Path::new(required(values, "methods-library")?);
        crate::methods::configure_methods_runtime_for_source(library)?;
        let request =
            serde_json::from_str(&read_json_transport(Path::new(required(values, "input")?))?)?;
        return emit_json(
            values,
            &crate::procedure_charts::run_numerical_procedure(&request)?,
        );
    }
    if command == "procedure-charts-run" {
        return procedure_charts_run(values);
    }
    if command == "transfer-choice" {
        let library = Path::new(required(values, "methods-library")?);
        let asked = request(command, values)?;
        let choice = crate::pipeline_workflow::transfer_choice(&asked, library)?;
        return emit_json(values, &choice);
    }
    if command == "generate" {
        let input = read_json_transport(Path::new(required(values, "input")?))?;
        let result = crate::generation::generate_variants_json(&input)?;
        let variants: Value = serde_json::from_str(&result)?;
        let seeds: Vec<String> = variants
            .as_array()
            .ok_or("native generator variants must be an array")?
            .iter()
            .map(|variant| {
                variant["seed"]
                    .as_u64()
                    .map(|seed| seed.to_string())
                    .ok_or("native generator variant lacks its u64 seed")
            })
            .collect::<std::result::Result<_, _>>()?;
        return emit_json(
            values,
            &json!({"schema": "nirs4all.generation.v1", "variants": variants, "seed_decimals": seeds}),
        );
    }
    if command == "generate_variants" {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Variants {
            recipe: Value,
            random_state: Option<u64>,
            sample: Option<usize>,
            #[serde(default)]
            start: usize,
            stop: Option<usize>,
        }
        let input: Variants =
            serde_json::from_str(&read_json_transport(Path::new(required(values, "input")?))?)?;
        let variants = crate::generate_variants(
            input.recipe,
            input.random_state,
            input.sample,
            input.start,
            input.stop,
        )?;
        return emit_json(values, &json!(variants));
    }
    if command == "expand_recipe" {
        let input = read_json_transport(Path::new(required(values, "input")?))?;
        let page = crate::generation::expand_recipe_json(&input)?;
        return emit_bytes(values, page.as_bytes());
    }
    if command == "get_keyword_registry" {
        let keywords = serde_json::from_str(&crate::generation::recipe_keywords_json()?)?;
        return emit_json(values, &keywords);
    }
    if matches!(command, "calibrate_predictions" | "apply_calibration") {
        let request = read_json_transport(Path::new(required(values, "input")?))?;
        let request = crate::conformal_rows::ConformalRequest::read(command, &request)?;
        let destination = values.get("destination").map(Path::new);
        let result = match values.get("archive").map(Path::new) {
            Some(archive) => {
                let budget = memory_budget(values)?;
                crate::conformal::on_archive(request, archive, destination, budget)?
            }
            None => request.answer()?,
        };
        return emit_json(values, &result);
    }
    if command == "calibrate" {
        let result = crate::pipeline_uncertainty::calibrate(
            models::place(values)?.into(),
            &request(command, values)?,
            values.get("destination").map(Path::new),
            Path::new(required(values, "methods-library")?),
            text_option(values, "run-id")?,
            memory_budget(values)?,
        )?;
        return emit_json(values, &result);
    }
    if command == "training_columns" {
        // The data of a training can stand in place of its model.
        let asked = request_with(command, values, "trained")?;
        let columns = match values.contains_key("archive") {
            true => models::open(values)?.training_columns(&asked)?,
            false => crate::pipeline_workflow::dsl_sources::training_columns(None, &asked)?,
        };
        return emit_json(values, &columns);
    }
    if matches!(
        command,
        "scoring_targets" | "prediction-names" | "explanation-summary"
    ) {
        let input = read_json_transport(Path::new(required(values, "input")?))?;
        let input: Value = serde_json::from_str(&input)?;
        let result = match command {
            "prediction-names" => nirs4all_io_crate::core::dataset_rows::prediction_names(&input)?,
            "explanation-summary" => crate::pipeline_workflow::explanation_summary(&input)?,
            _ => crate::pipeline_workflow::dsl_cut_target::scoring_targets(&input)?,
        };
        return emit_json(values, &result);
    }
    if matches!(
        command,
        "robustness" | "robustness_report" | "change_spectra"
    ) {
        let asked = request(command, values)?;
        let library = Path::new(required(values, "methods-library")?);
        let result = match (command, values.get("output-data")) {
            ("robustness_report", _) => robustness_report(&asked, library)?,
            ("change_spectra", None) => change_spectra(&asked, library)?,
            ("change_spectra", Some(folder)) => {
                let (datasets, scenario) = changed_datasets(&asked, library)?;
                json!({"scenario": scenario, "datasets": write_datasets(&datasets, folder)?})
            }
            _ => robustness(
                models::place(values)?.into(),
                &asked,
                library,
                text_option(values, "run-id")?,
                memory_budget(values)?,
            )?,
        };
        return emit_json(values, &result);
    }
    if matches!(command, "chart" | "compare_preprocessings") {
        let library = values.get("methods-library").map(Path::new);
        let _runtime = library
            .map(crate::methods::configure_methods_runtime_for_source)
            .transpose()?;
        if command == "compare_preprocessings" {
            let input = read_json_transport(Path::new(required(values, "input")?))?;
            let comparison = crate::compare_preprocessings(&serde_json::from_str(&input)?)?;
            return emit_bytes(values, &serde_json::to_vec(&comparison)?);
        }
        let asked = request(command, values)?;
        let format = values.get("format").map(|_| text_option(values, "format"));
        if let Some(path) = values.get("destination") {
            let (kind, bytes) = crate::charts::chart_output(&asked, None, "auto")?;
            let path = Path::new(path).with_extension(kind);
            write_new(&path, &bytes)?;
            return emit_json(values, &json!(path));
        }
        let chart =
            crate::charts::chart_json(&asked, format.transpose()?.unwrap_or("description"))?;
        return match values.get("output") {
            Some(path) => write_new(Path::new(path), &chart),
            None => Ok(std::io::stdout().write_all(&chart)?),
        };
    }
    if command == "pipeline_columns" {
        let asked = request(command, values)?;
        let source = match values.contains_key("source-id") {
            true => text_option(values, "source-id")?,
            false => "",
        };
        let library = Path::new(required(values, "methods-library")?);
        let columns = crate::pipeline_workflow::pipeline_columns(&asked, source, library)?;
        return emit_json(values, &columns);
    }
    unreachable!("all commands admitted by options have a handler")
}

/// Write each dataset as a frame in a new folder, and give the places of the files.
fn write_datasets(datasets: &[CheckedDataset], folder: &OsString) -> Result<Vec<PathBuf>> {
    let folder = Path::new(folder);
    std::fs::create_dir(folder)
        .map_err(|error| format!("--output-data {}: {error}", folder.display()))?;
    let written = datasets.iter().enumerate().map(|(number, dataset)| {
        let path = folder.join(format!("{number}.n4f"));
        write_new(&path, &dataset.frame().frame().write())?;
        Ok(path)
    });
    written.collect()
}

fn procedure_charts_run(values: &BTreeMap<String, OsString>) -> Result<()> {
    use crate::{run_procedure_charts, ProcedureChartRecipe, ProcedureChartSource};

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Procedure {
        #[serde(default)]
        sample_ids: Vec<String>,
        cols: usize,
        axis: Option<Vec<f64>>,
        package_id: String,
        operation: Option<crate::procedure_charts::ProcedureOperation>,
        targets: Option<crate::procedure_charts::ProcedureChartTargets>,
        #[serde(default)]
        paired: BTreeMap<String, crate::procedure_charts::ProcedureChartPairedSource>,
        #[serde(default)]
        references: BTreeMap<String, ProcedureChartSource>,
        #[serde(default)]
        independent_operators: std::collections::BTreeSet<String>,
        procedure_references: Option<Value>,
    }

    let request: Procedure =
        serde_json::from_str(&read_json_transport(Path::new(required(values, "input")?))?)?;
    let matrix = std::fs::read(Path::new(required(values, "matrix")?))?;
    if !matrix.len().is_multiple_of(8) {
        return Err("The procedure chart matrix must be row-major binary64 little-endian.".into());
    }
    let source = ProcedureChartSource {
        sample_ids: request.sample_ids,
        x: matrix
            .chunks_exact(8)
            .map(|bytes| f64::from_le_bytes(bytes.try_into().expect("binary64 width")))
            .collect(),
        cols: request.cols,
        axis: request.axis,
    };
    let library = Path::new(required(values, "methods-library")?);
    let sha = required(values, "methods-library-sha256")?
        .to_str()
        .ok_or("Methods library SHA-256 must be UTF-8")?;
    crate::methods_library::configure_attested_methods_library(library, sha)?;
    let has_roles = request.targets.is_some()
        || !request.paired.is_empty()
        || !request.references.is_empty()
        || request.procedure_references.is_some()
        || !request.independent_operators.is_empty();
    let result = if let Some(operation) = request.operation {
        if has_roles || values.contains_key("recipe") || values.contains_key("training-envelope") {
            return Err(
                "Supply a procedure operation or a chart recipe and its bindings exclusively"
                    .into(),
            );
        }
        crate::procedure_charts::run_procedure(&source, &operation, &request.package_id)?
    } else {
        let dsl = read_json_transport(Path::new(required(values, "recipe")?))?;
        let envelope = read_json_transport(Path::new(required(values, "training-envelope")?))?;
        let recipe = ProcedureChartRecipe {
            dsl_json: &dsl,
            training_envelope_json: &envelope,
            training_sample_ids: &source.sample_ids,
            package_id: &request.package_id,
        };
        if has_roles {
            use crate::procedure_charts::*;
            let inputs = ProcedureChartRoleInputs {
                procedure_references_json: &request
                    .procedure_references
                    .unwrap_or_else(|| json!({}))
                    .to_string(),
                targets: request.targets.as_ref(),
                paired: &request.paired,
            };
            run_procedure_charts_with_references(
                recipe,
                &source,
                inputs,
                ProcedureChartReferenceInputs {
                    sources: &request.references,
                    operators: &request.independent_operators,
                },
            )?
        } else {
            run_procedure_charts(recipe, &source)?
        }
    };
    emit_json(
        values,
        &json!({
            "record_json": result.record_json,
            "package_json": result.package_json,
            "recipe_sha256": format!("{:x}", Sha256::digest(result.dsl_json.as_bytes())),
            "matrix_sha256": format!("{:x}", Sha256::digest(&matrix)),
            "effective_input": result.effective_input,
            "runtime": result.runtime,
            "calls": result.calls,
        }),
    )
}

fn text_option<'a>(values: &'a BTreeMap<String, OsString>, key: &str) -> Result<&'a str> {
    required(values, key)?
        .to_str()
        .ok_or_else(|| format!("--{key} must be UTF-8").into())
}

fn emit_json(values: &BTreeMap<String, OsString>, value: &Value) -> Result<()> {
    let mut text = serde_json::to_vec_pretty(value)?;
    text.push(b'\n');
    emit_bytes(values, &text)
}

fn emit_bytes(values: &BTreeMap<String, OsString>, output: &[u8]) -> Result<()> {
    if let Some(path) = values.get("output") {
        let path = Path::new(path);
        std::fs::create_dir_all(path.parent().unwrap_or(Path::new("")))?;
        write_new(path, output)
    } else {
        // A host process does not flush the buffer of Rust at its end.
        let mut stdout = std::io::stdout();
        stdout.write_all(output)?;
        Ok(stdout.flush()?)
    }
}

// ---------------------------------------------------------------------------
// Canonical V1 `.n4a` container operations (`n4a-*`).
//
// These commands use generic V1 storage and the separate canonical action
// admission. Core opens the container and the owners (Core, DAG, Methods)
// decide what can be produced, predicted or retrained. This transport adds no
// method list, target-count or profile admission of its own, and it contains no
// parser, compiler or numerics: every record, recipe and archive is handed to
// the owner API as raw bytes or an opened file handle.
//
// `--memory-budget-bytes` declares authorized working memory. Absent, only the
// allocator and real host limits apply. It covers Core's allocations, never the
// on-disk size of a payload, and no other limit applies to archive content.
// ---------------------------------------------------------------------------

fn memory_budget(values: &BTreeMap<String, OsString>) -> Result<N4aMemoryBudget> {
    let Some(value) = values.get("memory-budget-bytes") else {
        return Ok(N4aMemoryBudget::host_allocator());
    };
    let text = value
        .to_str()
        .filter(|text| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit()))
        .ok_or("--memory-budget-bytes must be a decimal unsigned integer")?;
    let bytes = text
        .parse::<u64>()
        .map_err(|_| "--memory-budget-bytes exceeds the unsigned 64-bit range")?;
    Ok(N4aMemoryBudget::bytes(bytes))
}

fn n4a_command(command: &str, values: &BTreeMap<String, OsString>) -> Result<()> {
    let budget = memory_budget(values)?;
    match command {
        "inspect_n4a" => n4a_inspect(values, budget),
        "n4a-write" => n4a_write(values, budget),
        "n4a-read" => n4a_read(values, budget),
        _ => Err(format!("unknown archive command: {command}").into()),
    }
}

/// Materialize caller JSON through one charged, fallible allocation.
fn read_budgeted(path: &Path, budget: N4aMemoryBudget, what: &str) -> Result<Vec<u8>> {
    let file = File::open(path)
        .map_err(|error| format!("cannot open {what} {}: {error}", path.display()))?;
    let length = file.metadata()?.len();
    budget.admit(length)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(usize::try_from(length)?)?;
    file.take(length).read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Open the canonical V1 container as a file handle: only metadata stays in
/// memory.
fn open_canonical_archive(
    values: &BTreeMap<String, OsString>,
    budget: N4aMemoryBudget,
) -> Result<N4aFile> {
    Ok(open_n4a_file(
        Path::new(required(values, "archive")?),
        budget,
    )?)
}

fn require_expected_sha(actual: &str, expected: &OsString) -> Result<()> {
    if expected.to_str() != Some(actual) {
        return Err("archive bytes changed or expected archive SHA is invalid".into());
    }
    Ok(())
}

fn n4a_inspect(values: &BTreeMap<String, OsString>, budget: N4aMemoryBudget) -> Result<()> {
    let container = open_canonical_archive(values, budget)?;
    if let Some(expected) = values.get("expected-archive-sha256") {
        require_expected_sha(&container.receipt().container_sha256, expected)?;
    }
    // The shared owner-neutral view loads no Methods runtime and grants no operation.
    let mut report = n4a_container_view(&container);
    if let Some(object) = report.as_object_mut() {
        object.insert("operation".into(), json!("inspect_n4a"));
    }
    emit_json(values, &report)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct N4aMemberFile {
    path: String,
    file: PathBuf,
}

/// Two distinct new outputs must not alias each other.
fn disjoint_outputs(first: &Path, second: &Path) -> Result<()> {
    if first.starts_with(second) || second.starts_with(first) {
        return Err("n4a outputs overlap or refer to the same path".into());
    }
    Ok(())
}

/// Write a new container from caller manifest bytes and member files, or from
/// an immutable base plus replacements. Core derives sizes and hashes; payloads
/// stream from their files into the stage and are never interpreted.
fn n4a_write(values: &BTreeMap<String, OsString>, budget: N4aMemoryBudget) -> Result<()> {
    let destination = new_destination(Path::new(required(values, "destination")?))?;
    let output = new_destination(Path::new(required(values, "output")?))?;
    disjoint_outputs(&destination, &output)?;
    let base = values
        .get("archive")
        .map(|_| open_canonical_archive(values, budget))
        .transpose()?;
    if let Some(expected) = values.get("expected-archive-sha256") {
        let base = base
            .as_ref()
            .ok_or("--expected-archive-sha256 requires --archive")?;
        require_expected_sha(&base.receipt().container_sha256, expected)?;
    }
    let manifest_bytes =
        read_budgeted(Path::new(required(values, "manifest")?), budget, "manifest")?;
    let manifest = parse_n4a_manifest(&manifest_bytes, budget)?;
    let container_id = manifest.container_id.clone();
    let list_path = Path::new(required(values, "members")?);
    let list = read_budgeted(list_path, budget, "member list")?;
    let entries: Vec<N4aMemberFile> = serde_json::from_slice(&list)
        .map_err(|error| format!("member list must be a JSON array of {{path, file}}: {error}"))?;
    // Relative files resolve against the list's directory, so a list is portable.
    let list_directory = list_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let sources = entries
        .into_iter()
        .map(|entry| (entry.path, list_directory.join(entry.file)))
        .collect::<Vec<_>>();
    let stage_directory =
        tempfile::tempdir_in(destination.parent().ok_or("missing destination parent")?)?;
    let stage = stage_directory.path().join("container.n4a");
    let receipt = write_n4a_stage(
        &stage,
        N4aStreamRequest {
            manifest,
            members: sources
                .iter()
                .map(|(path, file)| N4aStreamInput { path, source: file })
                .collect(),
            base: base.as_ref().map(N4aStreamBase::File),
        },
        budget,
    )?;
    crate::publication::publish_file_noreplace(&stage, &destination)?;
    emit_json(
        values,
        &json!({
            "operation": "n4a-write",
            "destination": destination,
            "archive_sha256": receipt.container_sha256,
            "manifest_sha256": receipt.manifest_sha256,
            "byte_length": receipt.byte_length,
            "container_id": container_id,
            "base_archive_sha256": base.as_ref().map(|base| base.receipt().container_sha256.clone()),
            "members": receipt.members,
        }),
    )
}

/// Export exact bytes into a new directory using fixed numbered file names.
/// Archive paths are only data in the report; they never become OS paths.
fn n4a_read(values: &BTreeMap<String, OsString>, budget: N4aMemoryBudget) -> Result<()> {
    if values.contains_key("member") && values.contains_key("artifact") {
        return Err("--member and --artifact are mutually exclusive".into());
    }
    let directory = new_destination(Path::new(required(values, "directory")?))?;
    let output = new_destination(Path::new(required(values, "output")?))?;
    disjoint_outputs(&directory, &output)?;
    let container = open_canonical_archive(values, budget)?;
    if let Some(expected) = values.get("expected-archive-sha256") {
        require_expected_sha(&container.receipt().container_sha256, expected)?;
    }
    let (selection, selected): (Value, Vec<&str>) = if values.contains_key("member") {
        let path = text_option(values, "member")?;
        container
            .member_location(path)
            .ok_or_else(|| format!("archive has no member `{path}`"))?;
        (json!({"kind": "member", "value": path}), vec![path])
    } else if values.contains_key("artifact") {
        let id = text_option(values, "artifact")?;
        let paths = container
            .artifact_member_paths(id)
            .ok_or_else(|| format!("archive has no artifact `{id}`"))?;
        (
            json!({"kind": "artifact", "value": id}),
            paths.iter().map(String::as_str).collect(),
        )
    } else {
        let paths = container.manifest().members.iter();
        (
            json!({"kind": "all"}),
            paths.map(|member| member.path.as_str()).collect(),
        )
    };
    let receipt = container.receipt();
    let stage_directory =
        tempfile::tempdir_in(directory.parent().ok_or("missing directory parent")?)?;
    write_new(
        &stage_directory.path().join("manifest.json"),
        container.manifest_bytes(),
    )?;
    let mut members = Vec::with_capacity(selected.len());
    for (index, path) in selected.iter().enumerate() {
        let file = format!("member-{index:06}.bin");
        let mut staged = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(stage_directory.path().join(&file))?;
        // A failed copy leaves unverified bytes only in the discarded stage.
        container.copy_member_to(path, &mut staged)?;
        let declaration = container
            .member_digest(path)
            .ok_or("validated inventory member is absent")?;
        members.push(json!({
            "path": path, "file": file,
            "byte_length": declaration.byte_length, "sha256": declaration.sha256,
        }));
    }
    crate::publish_directory_noreplace(stage_directory.path(), &directory)?;
    emit_json(
        values,
        &json!({
            "operation": "n4a-read",
            "directory": directory,
            "archive_sha256": receipt.container_sha256,
            "manifest_sha256": receipt.manifest_sha256,
            "byte_length": receipt.byte_length,
            "container_id": container.manifest().container_id,
            "manifest_file": "manifest.json",
            "selection": selection,
            "members": members,
        }),
    )
}

/// Execute the shared archive command transport from a CLI or host binding.
/// The arguments exclude the executable name and use the same strict parser.
pub fn execute_archive_command(args: impl IntoIterator<Item = OsString>) -> Result<()> {
    let run = || options(args).and_then(|(command, values)| execute(&command, &values));
    match crate::methods::host::host_session() {
        Some(_) => run(), // The caller gave its hosts.
        // Each language is a program that the environment names.
        None => crate::methods::host::with_hosts(Vec::new(), run),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_can_name_the_file_of_its_dataset() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("wheat.csv");
        std::fs::write(&path, "1100,1102\n0.1,0.2\n0.3,0.4\n").unwrap();
        let input = folder.path().join("request.json");
        let asked = |fields: Value| {
            std::fs::write(&input, fields.to_string()).unwrap();
            let named = BTreeMap::from([("input".to_owned(), input.clone().into_os_string())]);
            let values = Values {
                named,
                data: Vec::new(),
            };
            request("run", &values)
        };
        let run = asked(json!({"pipeline": [], "dataset": path})).unwrap();
        assert_eq!(run.fields["dataset"], json!({"frame": 0}));
        let wheat = run.dataset("dataset").unwrap();
        assert_eq!(wheat.len(), 2);

        // The file of a written dataset, with the folds of the request.
        let written = folder.path().join("wheat.json");
        std::fs::write(&written, wheat.record().to_string()).unwrap();
        let names = wheat.record()["dataset"]["sample_ids"].clone();
        let fold = json!({"fold_id": "one", "train_sample_ids": [names[0]], "validation_sample_ids": [names[1]]});
        for place in [&path, &written] {
            let run = asked(json!({"dataset": place, "folds": [fold]})).unwrap();
            assert_eq!(run.fields, json!({"dataset": {"frame": 0}}));
            let folds = &run.dataset("dataset").unwrap().listed_folds;
            assert_eq!(folds.len(), 1, "{place:?}");
        }
        assert!(asked(json!({"dataset": folder.path().join("none.csv")})).is_err());
    }

    #[test]
    fn a_request_names_the_datasets_of_its_files_by_their_numbers() {
        let folder = tempfile::tempdir().unwrap();
        let place = |name: &str| folder.path().join(name);
        let dataset = crate::test_fixture::dataset(&crate::test_fixture::dense_training_record());
        std::fs::write(place("corn.n4f"), dataset.frame().frame().write()).unwrap();
        std::fs::write(place("request.json"), r#"{"dataset": {"frame": 1}}"#).unwrap();
        let asked = |files: &[&str]| {
            let mut args: Vec<OsString> = vec!["run".into()];
            args.extend(["--input".into(), place("request.json").into()]);
            for file in files {
                args.extend(["--data".into(), place(file).into()]);
            }
            let (command, values) = options(args).unwrap();
            request(&command, &values).map_err(|error| error.to_string())
        };
        let read = asked(&["corn.n4f", "corn.n4f"]).unwrap();
        let read = read.dataset("dataset").unwrap();
        assert_eq!(read.identity(), dataset.identity());
        assert_eq!(read.record(), dataset.record());
        assert!(asked(&["corn.n4f"]).unwrap().dataset("dataset").is_err());
        std::fs::write(place("text.n4f"), "text").unwrap();
        for file in ["text.n4f", "none.n4f"] {
            assert!(asked(&[file]).unwrap_err().contains(file));
        }
        assert!(options(["ask", "--data", "corn.n4f"].map(OsString::from)).is_err());
        assert!(options(["run", "--data", ""].map(OsString::from)).is_err());
    }

    #[test]
    fn public_commands_follow_the_table() {
        let api: Value =
            serde_json::from_str(include_str!("../../../../conformance/api.yaml")).unwrap();
        for (name, spec) in api["functions"].as_object().unwrap() {
            if let Some(command) = spec["command"].as_str() {
                assert_eq!(command, name);
                options([command.into()]).unwrap();
            }
        }
        let _ = (
            crate::run,
            crate::predict,
            crate::transform,
            crate::explain,
            crate::retrain,
            crate::calibrate,
            crate::robustness,
            crate::chart,
            crate::compare_preprocessings,
            crate::dataset,
            crate::diagnostics,
        );
        assert!(options(["pipeline-run".into()]).is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn native_workspace_capabilities_need_no_workspace_or_runtime() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("capabilities.json");
        let command = "workspace-capabilities";
        execute_archive_command([command.into(), "--output".into(), path.clone().into()]).unwrap();
        let reply: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(reply, crate::native_workspace::describe());
        for flag in ["--workspace", "--input", "--methods-library"] {
            assert!(options([command, flag, "unused"].map(OsString::from)).is_err());
        }
    }

    #[test]
    fn archive_identity_requires_exact_lowercase_raw_sha() {
        let sha = "a".repeat(64);
        assert!(require_expected_sha(&sha, &OsString::from("a".repeat(64))).is_ok());
        for value in ["A".repeat(64), "b".repeat(64), "a".repeat(63)] {
            assert!(require_expected_sha(&sha, &OsString::from(value)).is_err());
        }
    }

    #[test]
    fn n4a_commands_use_strict_options() {
        for args in [
            vec!["train"],
            vec!["n4a-read", "--output"],
            vec!["inspect_n4a", "--methods-library", "libn4m.so"],
            vec!["inspect_n4a", "--archive", "a", "--archive", "b"],
        ] {
            assert!(options(args.into_iter().map(OsString::from)).is_err());
        }
        for command in ["inspect_n4a", "n4a-read", "n4a-write"] {
            assert!(options([OsString::from(command)]).is_ok());
        }
        let source = |command| options([command, "--source-id", ""].map(OsString::from));
        assert!(source("run").is_ok());
        assert!(source("predict").is_err());
    }

    #[test]
    fn memory_budget_flag_is_optional_decimal_u64_on_every_n4a_command() {
        for command in ["inspect_n4a", "n4a-write", "n4a-read"] {
            let args = [command, "--memory-budget-bytes", "18446744073709551615"];
            let (_, values) = options(args.into_iter().map(OsString::from)).unwrap();
            assert_eq!(
                memory_budget(&values).unwrap(),
                N4aMemoryBudget::bytes(u64::MAX)
            );
        }
        let budget = |text: &str| {
            memory_budget(&BTreeMap::from([(
                "memory-budget-bytes".to_owned(),
                OsString::from(text),
            )]))
        };
        for bad in ["", "+1", "-1", "1.0", "1e9", " 1", "18446744073709551616"] {
            assert!(budget(bad).is_err(), "{bad:?}");
        }
        assert_eq!(
            memory_budget(&BTreeMap::new()).unwrap(),
            N4aMemoryBudget::host_allocator()
        );
    }

    #[test]
    fn n4a_inspect_refuses_a_non_container_without_output() {
        let directory = tempfile::tempdir().unwrap();
        let archive = directory.path().join("invalid.n4a");
        std::fs::write(&archive, b"not a canonical container").unwrap();
        let output = directory.path().join("must-not-exist.json");
        let named = BTreeMap::from([
            ("archive".to_owned(), archive.into_os_string()),
            ("output".to_owned(), output.clone().into_os_string()),
        ]);
        let args = Values {
            named,
            data: Vec::new(),
        };
        assert!(execute("inspect_n4a", &args).is_err());
        assert!(!output.exists());
    }
}

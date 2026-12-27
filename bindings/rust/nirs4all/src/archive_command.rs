//! Native archive transport for hosts that do not embed the Rust aggregate.
//!
//! Core validates the container and passes the original package bytes to DAG-ML.
//! DAG-ML owns package validation, process callbacks, hydration and replay. This
//! Dataset commands delegate construction to IO. Workflow commands compose
//! existing upstream entry points; the binary never interprets numerical state.

use std::collections::BTreeMap;
use std::error::Error;
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::archive_view::native_package_view as archive_v2_view;
use crate::n4a::{parse_n4a_manifest, N4aMemoryBudget, OwnedN4a};
use crate::n4a_file::{
    open_n4a_file, write_n4a_stage, N4aFile, N4aStreamBase, N4aStreamInput, N4aStreamRequest,
};
use crate::n4a_native_package::{open_native_package, LoadedNativePackage};
use crate::n4a_owner_native::{
    parse_native_recipe_json, predict_n4a_model, produce_n4a_native_with_view,
    produce_unscored_n4a_native, retrain_n4a_native, NativeActionRequest, NativeInput,
    NativeProduceRequest, NativeRetrainRequest, NativeRuntime, NativeSchemaPolicy, RetrainMode,
};
use crate::n4a_owner_portable::n4a_container_view;
use crate::pipeline_robustness::{
    robustness_datasets, robustness_pipeline, robustness_predictions,
};
use crate::{
    preflight_methods_archive_v2_library, replay_methods_archive_v2_loaded_json,
    replay_methods_archive_v3_loaded_json, run_dense_regression_workflow,
    DenseRegressionPreprocessing, DenseRegressionWorkflowRequest, MethodsArchiveReplayJsonRequest,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

#[cfg(not(target_arch = "wasm32"))]
mod datasets;
#[cfg(not(target_arch = "wasm32"))]
mod models;
#[cfg(not(target_arch = "wasm32"))]
mod project;
mod roles;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn options(
    args: impl IntoIterator<Item = OsString>,
) -> Result<(String, BTreeMap<String, OsString>)> {
    let mut args = args.into_iter();
    let command = args.next().unwrap_or("help".into());
    let mut command = command.into_string().map_err(|_| "command must be UTF-8")?;
    if matches!(command.as_str(), "--help" | "-h") {
        command = "help".into();
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(allowed) = project::options(&command)
        .or_else(|| models::options(&command))
        .or_else(|| datasets::options(&command))
    {
        return named_values(command, allowed, args);
    }
    if !matches!(
        command.as_str(),
        "inspect"
            | "read-member"
            | "replay-process"
            | "replay-methods"
            | "dataset-normalize"
            | "dataset-content"
            | "dataset-compatible-schemas"
            | "dataset-u07-sources"
            | "multimodal-replay-inputs"
            | "multimodal-predictor-check"
            | "native-multimodal-run"
            | "native-multimodal-load"
            | "native-multimodal-predict"
            | "native-multimodal-export"
            | "pipeline-retrain"
            | "native-multimodal-retrain"
            | "portable-pipeline-expand"
            | "portable-pipeline-plan"
            | "portable-pipeline-run"
            | "pipeline-run"
            | "pipeline-export"
            | "pipeline-load"
            | "pipeline-save"
            | "results-read"
            | "pipeline-predict"
            | "conformal-pipeline"
            | "robustness-pipeline"
            | "robustness-predictions"
            | "robustness-datasets"
            | "pipeline-explain"
            | "training-columns"
            | "scoring-targets"
            | "pipeline-trained-on"
            | "pipeline-columns"
            | "transfer-choice"
            | "workflow-run"
            | "workflow-predict"
            | "workflow-load"
            | "training-result-view"
            | "procedure-results-content-types"
            | "procedure-charts-run"
            | "numerical-procedure-run"
            | "role-fit"
            | "role-select"
            | "role-apply"
            | "methods-manifest"
            | "stack-export-affine"
            | "workspace"
            | "workspace-capabilities"
            | "runtime-bind-training"
            | "runtime-inventory"
            | "runtime-restore"
            | "runtime-resolve-r"
            | "runtime-resolve-python"
            | "runtime-prepare-python"
            | "runtime-prepare-r"
            | "chart"
            | "experiment-open"
            | "experiment-save"
            | "publish-directory"
            | "generate"
            | "recipe-expand"
            | "recipe-keywords"
            | "tuning-run"
            | "tuning-load"
            | "conformal-calibrate"
            | "conformal-predict"
            | "conformal-load"
            | "conformal-metrics"
            | "conformal-predictions"
            | "robustness"
            | "n4a-inspect"
            | "n4a-write"
            | "n4a-read"
            | "n4a-produce"
            | "n4a-predict"
            | "n4a-retrain"
    ) {
        return Err(format!("unknown archive command: {command}; `help` lists them").into());
    }
    let allowed: &[&str] = match command.as_str() {
        "dataset-normalize"
        | "dataset-u07-sources"
        | "dataset-content"
        | "multimodal-predictor-check"
        | "dataset-compatible-schemas" => &["input", "output"],
        "multimodal-replay-inputs" => &["archive", "input", "output", "workdir"],
        "runtime-resolve-r" => &["input", "output", "bundle"],
        "runtime-prepare-r" => &[
            "input",
            "output",
            "destination",
            "bundle",
            "restore-inventory-sha256",
        ],
        "runtime-restore" => &["input", "output", "workspace", "destination"],
        "runtime-resolve-python" => &["input", "output", "python", "uv", "wheelhouse"],
        "runtime-prepare-python" => &[
            "input",
            "output",
            "destination",
            "python",
            "uv",
            "wheelhouse",
            "restore-inventory-sha256",
        ],
        "runtime-bind-training" => &["input", "output", "training-request"],
        "runtime-inventory" => &["input", "output"],
        "workspace" => &["workspace", "input", "output", "methods-library"],
        "chart" => &[
            "input",
            "output",
            "format",
            "methods-library",
            "destination",
        ],
        "experiment-open" => &["input", "output"],
        "pipeline-save" => &["input", "destination", "output"],
        "pipeline-load" => &["input", "archive", "output"],
        "results-read" => &["input", "output"],
        "experiment-save" => &["input", "destination", "archive", "output"],
        "publish-directory" => &["input", "destination", "output"],
        "workflow-load" | "training-result-view" => &["archive", "output"],
        "procedure-results-content-types" | "workspace-capabilities" => &["output"],
        "stack-export-affine"
        | "numerical-procedure-run"
        | "role-fit"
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
        "generate" | "recipe-expand" | "conformal-metrics" => &["input", "output"],
        "recipe-keywords" => &["output"],
        "robustness" => &["input", "archive", "methods-library", "run-id", "output"],
        "conformal-load" | "tuning-load" => &["archive", "output"],
        "robustness-pipeline" => &[
            "input",
            "archive",
            "methods-library",
            "run-id",
            "output",
            "memory-budget-bytes",
        ],
        "training-columns" | "scoring-targets" => &["input", "output"],
        "robustness-predictions" | "robustness-datasets" => &["input", "methods-library", "output"],
        "conformal-pipeline" => &[
            "input",
            "archive",
            "destination",
            "methods-library",
            "run-id",
            "output",
            "memory-budget-bytes",
        ],
        "conformal-predictions" => &[
            "input",
            "archive",
            "destination",
            "output",
            "memory-budget-bytes",
        ],
        "tuning-run" => &[
            "input",
            "source-id",
            "trials",
            "seed",
            "sampler",
            "metric",
            "methods-library",
            "checkpoint-archive",
            "archive",
            "run-id",
            "output",
            "results-directory",
        ],
        "conformal-calibrate" => &[
            "input",
            "archive",
            "destination",
            "source-id",
            "methods-library",
            "run-id",
            "coverages",
            "small-sample-policy",
            "output",
        ],
        "pipeline-export" | "native-multimodal-export" => &["input", "output", "destination"],
        "native-multimodal-run"
        | "native-multimodal-load"
        | "native-multimodal-predict"
        | "native-multimodal-retrain" => &["input", "output", "methods-library", "run-id"],
        "portable-pipeline-expand" | "portable-pipeline-plan" => {
            &["input", "output", "definition-yaml"]
        }
        "portable-pipeline-run" => &["input", "output", "methods-library", "definition-yaml"],
        "pipeline-run" => &[
            "input",
            "output",
            "source-id",
            "methods-library",
            "run-id",
            "progress",
            "trials",
            "stop",
        ],
        "pipeline-predict" | "pipeline-retrain" => {
            &["input", "output", "source-id", "methods-library", "run-id"]
        }
        "pipeline-explain" => &["input", "archive", "output", "methods-library", "run-id"],
        "pipeline-trained-on" => &["input", "output"],
        "pipeline-columns" => &["input", "output", "source-id", "methods-library"],
        "transfer-choice" => &["input", "output", "methods-library"],
        "workflow-run" => &[
            "input",
            "source-id",
            "components",
            "preprocessing",
            "methods-library",
            "archive",
            "run-id",
            "output",
            "results-directory",
        ],
        "workflow-predict" | "conformal-predict" => &[
            "input",
            "archive",
            "methods-library",
            "methods-library-sha256",
            "run-id",
            "output",
        ],
        // Canonical V1 `.n4a` operations. None of them accepts a recipe on
        // retrain, a phase, an adapter or a controller: owners decide.
        "n4a-inspect" => &[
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
        "n4a-produce" => &[
            "input",
            "recipe",
            "source-id",
            "methods-library",
            "methods-library-sha256",
            "run-id",
            "container-id",
            "archive",
            "embed-training-record",
            "prediction-names",
            "output",
            "memory-budget-bytes",
        ],
        "n4a-predict" => &[
            "archive",
            "expected-archive-sha256",
            "entrypoint",
            "input",
            "source-id",
            "partition",
            "request-id",
            "run-id",
            "methods-library",
            "methods-library-sha256",
            "output",
            "memory-budget-bytes",
        ],
        "n4a-retrain" => &[
            "archive",
            "expected-archive-sha256",
            "input",
            "run-id",
            "container-id",
            "destination",
            "embed-training-record",
            "methods-library",
            "methods-library-sha256",
            "mode",
            "new-model",
            "output",
            "memory-budget-bytes",
        ],
        "inspect" => &["archive", "output"],
        "read-member" => &["archive", "member", "output", "expected-archive-sha256"],
        "replay-methods" => &[
            "archive",
            "expected-archive-sha256",
            "request",
            "envelopes",
            "methods-inputs",
            "methods-library",
            "methods-library-sha256",
            "output",
            "outcome-id",
            "run-id",
        ],
        _ => &[
            "archive",
            "expected-archive-sha256",
            "dag-cli",
            "request",
            "envelopes",
            "trusted-controllers",
            "adapter",
            "output",
            "outcome-id",
            "run-id",
            "process-timeout-ms",
        ],
    };
    named_values(command, allowed, args)
}

fn named_values(
    command: String,
    allowed: &[&str],
    mut args: impl Iterator<Item = OsString>,
) -> Result<(String, BTreeMap<String, OsString>)> {
    let mut values = BTreeMap::new();
    while let Some(key) = args.next() {
        let key = key
            .into_string()
            .map_err(|_| "option names must be UTF-8")?;
        if ["--help", "-h"].contains(&key.as_str()) {
            let usage = project::usage(&command, allowed);
            return Ok(("help".into(), [("usage".into(), usage.into())].into()));
        }
        let key = key.strip_prefix("--").ok_or_else(|| {
            format!("expected a named --option, not `{key}`; `help` lists the commands")
        })?;
        let native_options = matches!(
            command.as_str(),
            "inspect"
                | "read-member"
                | "replay-methods"
                | "replay-process"
                | "workflow-load"
                | "training-result-view"
                | "workflow-predict"
                | "conformal-predict"
                | "conformal-load"
                | "conformal-calibrate"
                | "tuning-load"
                | "multimodal-replay-inputs"
                | "robustness"
        );
        if !(allowed.contains(&key)
            || native_options && matches!(key, "entrypoint" | "memory-budget-bytes"))
        {
            return Err(format!("unsupported {command} option: --{key}").into());
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for --{key}"))?;
        // An empty name reads every source.
        let every_source =
            matches!(command.as_str(), "pipeline-run" | "pipeline-columns") && key == "source-id";
        if value.is_empty() && !every_source || values.insert(key.to_owned(), value).is_some() {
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
    values
        .get(key)
        .ok_or_else(|| format!("missing --{key}").into())
}

fn validated_view(archive: &LoadedNativePackage) -> Result<Value> {
    Ok(archive.view())
}

fn ensure_archive_identity(view: &Value, expected: &OsString) -> Result<()> {
    let expected = expected.to_str().ok_or("archive SHA must be UTF-8")?;
    if expected.len() != 64
        || !expected
            .bytes()
            .all(|value| value.is_ascii_hexdigit() && !value.is_ascii_uppercase())
        || view.get("archive_sha256").and_then(Value::as_str) != Some(expected)
    {
        return Err("archive bytes changed or expected archive SHA is invalid".into());
    }
    Ok(())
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

fn is_json(path: &Path) -> bool {
    path.extension().is_some_and(|suffix| suffix == "json")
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

struct TrainingDestinations {
    archive: PathBuf,
    results: Option<PathBuf>,
}

fn training_destinations(values: &BTreeMap<String, OsString>) -> Result<TrainingDestinations> {
    let archive = new_destination(Path::new(required(values, "archive")?))?;
    let results = values
        .get("results-directory")
        .map(|path| new_destination(Path::new(path)))
        .transpose()?;
    let output = values
        .get("output")
        .map(|path| new_destination(Path::new(path)))
        .transpose()?;
    let paths = std::iter::once(&archive)
        .chain(results.iter())
        .chain(output.iter())
        .collect::<Vec<_>>();
    for (index, path) in paths.iter().enumerate() {
        for other in paths.iter().skip(index + 1) {
            if path.starts_with(other) || other.starts_with(path) {
                return Err("training destinations overlap or refer to the same path".into());
            }
        }
    }
    Ok(TrainingDestinations { archive, results })
}

struct PublishedPathIdentity {
    #[cfg(unix)]
    handle: File,
}

impl PublishedPathIdentity {
    fn capture(path: &Path) -> Result<Self> {
        #[cfg(unix)]
        {
            Ok(Self {
                handle: File::open(path)?,
            })
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            Ok(Self {})
        }
    }

    fn matches(&self, path: &Path) -> bool {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let Ok(expected) = self.handle.metadata() else {
                return false;
            };
            let Ok(current) = std::fs::symlink_metadata(path) else {
                return false;
            };
            // Retaining the handle prevents reuse of a removed inode. Never
            // follow a replacement symlink, even when it points to our bytes.
            !current.file_type().is_symlink()
                && expected.dev() == current.dev()
                && expected.ino() == current.ino()
        }
        #[cfg(not(unix))]
        {
            // Stable std exposes no portable strong filesystem identity.
            // Preserve outputs on rollback rather than guess with timestamps
            // or delete another writer's replacement, including identical bytes.
            let _ = path;
            false
        }
    }
}

struct PublishedTrainingPath {
    path: PathBuf,
    directory: bool,
    identity: PublishedPathIdentity,
}

impl PublishedTrainingPath {
    fn staged(source: &Path, destination: &Path) -> Result<Self> {
        let kind = std::fs::symlink_metadata(source)?.file_type();
        if !kind.is_file() && !kind.is_dir() {
            return Err("training stage must contain only regular files and directories".into());
        }
        let identity = PublishedPathIdentity::capture(source)?;
        #[cfg(unix)]
        if !identity.matches(source) {
            return Err("training stage changed while recording publication identity".into());
        }
        Ok(Self {
            path: destination.to_owned(),
            directory: kind.is_dir(),
            identity,
        })
    }
}

fn staged_training_inventory(
    source: &Path,
    destination: &Path,
) -> Result<Vec<PublishedTrainingPath>> {
    let root = PublishedTrainingPath::staged(source, destination)?;
    let mut inventory = Vec::new();
    if root.directory {
        for entry in std::fs::read_dir(source)? {
            let entry = entry?;
            inventory.extend(staged_training_inventory(
                &entry.path(),
                &destination.join(entry.file_name()),
            )?);
        }
    }
    // Parent-first ordering lets rollback remove children before their empty
    // directories, without enumerating or claiming any later foreign member.
    inventory.insert(0, root);
    Ok(inventory)
}

#[derive(Default)]
struct PublishedTrainingOutputs {
    owned: Vec<PublishedTrainingPath>,
    committed: bool,
}

impl PublishedTrainingOutputs {
    fn publish(
        archive_stage: &Path,
        results_stage: Option<&Path>,
        destinations: &TrainingDestinations,
    ) -> Result<Self> {
        let mut published = Self::default();
        let archive = PublishedTrainingPath::staged(archive_stage, &destinations.archive)?;
        let results = match (results_stage, destinations.results.as_ref()) {
            (Some(stage), Some(target)) => staged_training_inventory(stage, target)?,
            _ => Vec::new(),
        };
        // The stage is in the destination parent: an exclusive name
        // publishes complete bytes and never replaces another invocation.
        crate::publication::publish_file_noreplace(archive_stage, &destinations.archive)?;
        published.owned.push(archive);
        if let (Some(stage), Some(target)) = (results_stage, destinations.results.as_ref()) {
            crate::publish_directory_noreplace(stage, target)?;
            published.owned.extend(results);
        }
        Ok(published)
    }
}

impl Drop for PublishedTrainingOutputs {
    fn drop(&mut self) {
        if !self.committed {
            for entry in self.owned.iter().rev() {
                let parents_unchanged = self
                    .owned
                    .iter()
                    .filter(|parent| {
                        parent.directory
                            && entry.path != parent.path
                            && entry.path.starts_with(&parent.path)
                    })
                    .all(|parent| parent.identity.matches(&parent.path));
                if !parents_unchanged || !entry.identity.matches(&entry.path) {
                    continue;
                }
                if entry.directory {
                    // A foreign member keeps this directory nonempty and safe.
                    let _ = std::fs::remove_dir(&entry.path);
                } else {
                    let _ = std::fs::remove_file(&entry.path);
                }
            }
        }
    }
}

fn staged_results(
    training: &dag_ml_core::TrainingOutcome,
    dataset: &crate::DatasetPackage,
    source_id: &str,
    destination: Option<&Path>,
) -> Result<Option<(tempfile::TempDir, PathBuf)>> {
    destination
        .map(|target| {
            let temporary = tempfile::tempdir_in(target.parent().ok_or("missing results parent")?)?;
            let stage = temporary.path().join("results");
            crate::results::write_training_results(training, dataset, source_id, &stage)?;
            Ok((temporary, stage))
        })
        .transpose()
}

fn read_json_transport(path: &Path) -> Result<String> {
    Ok(std::fs::read_to_string(path)?)
}

fn selected_native_entry(values: &BTreeMap<String, OsString>) -> Result<Option<&str>> {
    values
        .get("entrypoint")
        .map(|value| {
            value
                .to_str()
                .ok_or_else(|| "entrypoint must be UTF-8".into())
        })
        .transpose()
}

fn selected_native_archive(
    path: &Path,
    values: &BTreeMap<String, OsString>,
) -> Result<LoadedNativePackage> {
    let archive =
        open_native_package(path, selected_native_entry(values)?, memory_budget(values)?)?;
    archive.predictor_package()?;
    Ok(archive)
}

fn replay_methods(
    archive: &LoadedNativePackage,
    _view: &Value,
    values: &BTreeMap<String, OsString>,
) -> Result<()> {
    let library = Path::new(required(values, "methods-library")?).to_path_buf();
    let library_sha = required(values, "methods-library-sha256")?
        .to_str()
        .ok_or("Methods library SHA must be UTF-8")?;
    // This existing native preflight pins an exact private library snapshot and
    // checks the Methods ABI. No model state or fit is created by this bridge.
    preflight_methods_archive_v2_library(&library, library_sha)?;
    let input = MethodsArchiveReplayJsonRequest {
        request_json: read_json_transport(Path::new(required(values, "request")?))?,
        data_envelopes_json: read_json_transport(Path::new(required(values, "envelopes")?))?,
        methods_inputs_json: read_json_transport(Path::new(required(values, "methods-inputs")?))?,
        methods_library_path: library,
        outcome_id: required(values, "outcome-id")?
            .to_str()
            .ok_or("outcome ID must be UTF-8")?
            .to_owned(),
        run_id: required(values, "run-id")?
            .to_str()
            .ok_or("run ID must be UTF-8")?
            .to_owned(),
        warnings_json: "[]".to_owned(),
        diagnostics_json: "{}".to_owned(),
    };
    let outcome = if archive.reference().schema_version() == 2 {
        replay_methods_archive_v2_loaded_json(archive, input)?
    } else {
        replay_methods_archive_v3_loaded_json(archive, input)?
    };
    write_new(Path::new(required(values, "output")?), outcome.as_bytes())
}

// Host decoders can collapse singleton dimensions. Validate the original
// N4MF wire shape before decoding in the host or invoking a state codec.
fn check_multimodal_predictor(input: &str) -> Result<()> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Envelope {
        schema: String,
        schema_version: u32,
        #[serde(rename = "recipe")]
        _recipe: serde::de::IgnoredAny,
        #[serde(rename = "source_schemas")]
        _source_schemas: serde::de::IgnoredAny,
        target_names: [String; 1],
        state: Vec<u8>,
    }
    let record: Envelope = serde_json::from_str(input)
        .map_err(|error| format!("Invalid multimodal predictor envelope: {error}"))?;
    if record.schema != "nirs4all.multimodal-predictor.v1"
        || record.schema_version != 1
        || record.target_names[0].trim().is_empty()
        || record.state.is_empty()
        || record.state.len() > 67_108_864
    {
        return Err("Invalid multimodal predictor envelope".into());
    }
    Ok(())
}

fn execute(command: &str, values: &BTreeMap<String, OsString>) -> Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    if project::options(command).is_some() {
        return project::execute(command, values);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if datasets::options(command).is_some() {
        return datasets::execute(values);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if models::options(command).is_some() {
        return models::execute(command, values);
    }
    if command == "multimodal-predictor-check" {
        check_multimodal_predictor(&read_json_transport(Path::new(required(values, "input")?))?)?;
        return emit_json(values, &json!({"valid":true}));
    }
    if command == "runtime-restore" {
        #[cfg(not(unix))]
        return Err("unsupported_runtime_provider".into());
        #[cfg(unix)]
        {
            let input = read_json_transport(Path::new(required(values, "input")?))?;
            return emit_json(
                values,
                &crate::runtime_restore::restore(
                    Path::new(required(values, "workspace")?),
                    Path::new(required(values, "destination")?),
                    &input,
                )?,
            );
        }
    }
    if matches!(command, "runtime-prepare-r" | "runtime-resolve-r") {
        #[cfg(not(target_os = "linux"))]
        return Err("unsupported_runtime_provider".into());
        #[cfg(target_os = "linux")]
        {
            let input = read_json_transport(Path::new(required(values, "input")?))?;
            let bundle = Path::new(required(values, "bundle")?);
            if command == "runtime-resolve-r" {
                return emit_json(values, &crate::r_provider::resolve(&input, bundle)?);
            }
            return emit_json(
                values,
                &crate::r_provider::prepare(
                    &input,
                    Path::new(required(values, "destination")?),
                    bundle,
                    values
                        .get("restore-inventory-sha256")
                        .map(|v| v.to_str().ok_or("invalid_restore_digest"))
                        .transpose()?,
                )?,
            );
        }
    }
    if command == "runtime-resolve-python" {
        #[cfg(not(unix))]
        return Err("unsupported_runtime_provider".into());
        #[cfg(unix)]
        {
            let input = read_json_transport(Path::new(required(values, "input")?))?;
            return emit_json(
                values,
                &crate::python_provider::resolve(
                    &input,
                    Path::new(required(values, "python")?),
                    Path::new(required(values, "uv")?),
                    Path::new(required(values, "wheelhouse")?),
                )?,
            );
        }
    }
    if command == "runtime-prepare-python" {
        #[cfg(not(unix))]
        return Err("unsupported_runtime_provider".into());
        #[cfg(unix)]
        {
            let input = read_json_transport(Path::new(required(values, "input")?))?;
            return emit_json(
                values,
                &crate::python_provider::prepare(
                    &input,
                    Path::new(required(values, "destination")?),
                    Path::new(required(values, "python")?),
                    Path::new(required(values, "uv")?),
                    Path::new(required(values, "wheelhouse")?),
                    values
                        .get("restore-inventory-sha256")
                        .map(|v| v.to_str().ok_or("invalid_restore_digest"))
                        .transpose()?,
                )?,
            );
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    if command == "runtime-bind-training" {
        let input = read_json_transport(Path::new(required(values, "input")?))?;
        let request = read_json_transport(Path::new(required(values, "training-request")?))?;
        return emit_json(
            values,
            &crate::native_workspace::bind_training(&request, &input)?,
        );
    }
    #[cfg(not(target_arch = "wasm32"))]
    if command == "runtime-inventory" {
        let input = read_json_transport(Path::new(required(values, "input")?))?;
        return emit_json(values, &crate::native_workspace::runtime_inventory(&input)?);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if command == "workspace-capabilities" {
        return emit_json(values, &crate::native_workspace::describe());
    }
    #[cfg(not(target_arch = "wasm32"))]
    if command == "workspace" {
        let request = read_json_transport(Path::new(required(values, "input")?))?;
        let response = crate::native_workspace::execute(
            Path::new(required(values, "workspace")?),
            &request,
            values.get("methods-library").map(Path::new),
        )?;
        return emit_json(values, &response);
    }
    if matches!(
        command,
        "portable-pipeline-expand" | "portable-pipeline-plan" | "portable-pipeline-run"
    ) {
        let mut record: Value = {
            let input = read_json_transport(Path::new(required(values, "input")?))?;
            crate::portable_execution::check_json_keys(&input)?;
            serde_json::from_str(&input)?
        };
        if let Some(path) = values.get("definition-yaml") {
            let request = record
                .as_object_mut()
                .ok_or("expected a portable request object")?;
            if request.contains_key("definition") {
                return Err("cannot combine definition with --definition-yaml".into());
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                let source = std::fs::read_to_string(path)
                    .map_err(|error| format!("cannot read --definition-yaml as UTF-8: {error}"))?;
                let definition = crate::portable_execution::decode_definition(&source)
                    .map_err(|error| format!("invalid --definition-yaml: {error}"))?;
                request.insert("definition".into(), definition);
            }
            #[cfg(target_arch = "wasm32")]
            return Err(format!("--definition-yaml requires a native host: {path:?}").into());
        }
        let result = if command == "portable-pipeline-expand" {
            crate::portable_execution::expand(&record)?
        } else if command == "portable-pipeline-plan" {
            crate::portable_execution::plan(&record)?
        } else {
            crate::portable_execution::run(
                &record,
                Path::new(required(values, "methods-library")?),
            )?
        };
        return emit_json(values, &result);
    }
    // Canonical V1 containers are routed before every legacy archive loader.
    if command.starts_with("n4a-") {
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
    if command == "training-result-view" {
        return training_result_view(values);
    }
    if command == "stack-export-affine" {
        let model =
            serde_json::from_str(&read_json_transport(Path::new(required(values, "input")?))?)?;
        let bytes = crate::pipeline_workflow::export_stack_affine(
            &model,
            Path::new(required(values, "methods-library")?),
        )?;
        return emit_json(values, &json!({"n4mm":bytes}));
    }
    if matches!(
        command,
        "role-fit" | "role-select" | "role-apply" | "methods-manifest"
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
    if command == "procedure-results-content-types" {
        let members: serde_json::Map<String, Value> = dag_ml_core::PROCEDURE_RESULTS_CONTENT_TYPES
            .iter()
            .map(|declaration| {
                (declaration.member.to_owned(), json!({
                    "id": declaration.id, "version": declaration.version,
                    "kind": declaration.kind, "fingerprint_profile": declaration.fingerprint_profile,
                }))
            })
            .collect();
        return emit_json(values, &Value::Object(members));
    }
    if command == "dataset-content" || command == "dataset-compatible-schemas" {
        let input: Value =
            serde_json::from_str(&read_json_transport(Path::new(required(values, "input")?))?)?;
        if command == "dataset-content" {
            let bytes = nirs4all_io_crate::core::public_dataset::dataset_content_bytes(&input)?;
            let fingerprint = format!("{:x}", Sha256::digest(&bytes));
            return emit_json(
                values,
                &json!({"canonical_content_utf8": String::from_utf8(bytes)?, "fingerprint": fingerprint}),
            );
        }
        let saved = nirs4all_io_crate::core::public_dataset::compatible_source_schemas(
            &input["current"],
            &input["saved"],
        )?;
        return emit_json(values, &saved);
    }
    if command == "multimodal-replay-inputs" {
        return multimodal_replay_inputs(values);
    }
    if command == "robustness" {
        return robustness(values);
    }
    if command == "transfer-choice" {
        let request: Value =
            serde_json::from_str(&read_json_transport(Path::new(required(values, "input")?))?)?;
        let library = Path::new(required(values, "methods-library")?);
        let choice = crate::pipeline_workflow::transfer_choice(&request, library)?;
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
    if command == "recipe-expand" {
        let input = read_json_transport(Path::new(required(values, "input")?))?;
        let page = crate::generation::expand_recipe_json(&input)?;
        return emit_bytes(values, page.as_bytes());
    }
    if command == "recipe-keywords" {
        let keywords = serde_json::from_str(&crate::generation::recipe_keywords_json()?)?;
        return emit_json(values, &keywords);
    }
    if command == "tuning-run" {
        return tuning_run(values);
    }
    if command == "tuning-load" {
        return tuning_load(values);
    }
    if command == "conformal-calibrate" {
        return conformal_calibrate(values);
    }
    if command == "conformal-predict" {
        return workflow_predict(values, true);
    }
    if command == "conformal-load" {
        let archive = selected_native_archive(Path::new(required(values, "archive")?), values)?;
        let package = archive.predictor_package()?.clone();
        let calibration = package
            .conformal_calibration
            .ok_or("archive has no calibrator")?;
        return emit_json(
            values,
            &json!({"schema": "nirs4all.calibrated.v1", "calibration": calibration}),
        );
    }
    if command == "conformal-predictions" {
        let request = read_json_transport(Path::new(required(values, "input")?))?;
        let destination = values.get("destination").map(Path::new);
        let result = match values.get("archive").map(Path::new) {
            Some(archive) => {
                let budget = memory_budget(values)?;
                crate::conformal::conformal_archive_request(&request, archive, destination, budget)?
            }
            None => crate::conformal::conformal_request(&request)?,
        };
        return emit_json(values, &result);
    }
    if command == "conformal-pipeline" {
        let result = crate::pipeline_uncertainty::conformal_pipeline(
            &read_json_transport(Path::new(required(values, "input")?))?,
            values.get("archive").map(Path::new),
            values.get("destination").map(Path::new),
            Path::new(required(values, "methods-library")?),
            text_option(values, "run-id")?,
            memory_budget(values)?,
        )?;
        return emit_json(values, &result);
    }
    if matches!(command, "training-columns" | "scoring-targets") {
        use crate::pipeline_workflow::{dsl_cut_target, dsl_sources};
        let input = read_json_transport(Path::new(required(values, "input")?))?;
        let input = serde_json::from_str(&input)?;
        let result = match command {
            "scoring-targets" => dsl_cut_target::scoring_targets(&input)?,
            _ => dsl_sources::training_columns(&input)?,
        };
        return emit_json(values, &result);
    }
    if command.starts_with("robustness-") {
        let input = read_json_transport(Path::new(required(values, "input")?))?;
        let library = Path::new(required(values, "methods-library")?);
        let result = match command {
            "robustness-predictions" => robustness_predictions(&input, library)?,
            "robustness-datasets" => robustness_datasets(&input, library)?,
            _ => {
                let archive = values.get("archive").map(Path::new);
                let budget = memory_budget(values)?;
                robustness_pipeline(
                    &input,
                    archive,
                    library,
                    text_option(values, "run-id")?,
                    budget,
                )?
            }
        };
        return emit_json(values, &result);
    }
    if command == "conformal-metrics" {
        let input: Value =
            serde_json::from_str(&read_json_transport(Path::new(required(values, "input")?))?)?;
        let calibration = if let Some(raw) = input.get("calibration_json") {
            if input.get("calibration").is_some() {
                return Err("ambiguous calibration transport".into());
            }
            let envelope: Value =
                serde_json::from_str(raw.as_str().ok_or("calibration_json must be a string")?)?;
            envelope["calibration"].clone()
        } else {
            input["calibration"].clone()
        };
        let intervals = if let Some(raw) = input.get("prediction_json") {
            if input.get("intervals").is_some() {
                return Err("ambiguous interval transport".into());
            }
            let prediction: Value =
                serde_json::from_str(raw.as_str().ok_or("prediction_json must be a string")?)?;
            prediction["interval_block"].clone()
        } else {
            input["intervals"].clone()
        };
        let result = crate::conformal_json::conformal_metrics_json(
            &serde_json::to_string(&calibration)?,
            &serde_json::to_string(&intervals)?,
            &serde_json::to_string(&input["truth"])?,
        )?;
        return emit_json(values, &serde_json::from_str(&result)?);
    }
    if command == "workflow-load" {
        return workflow_load(values);
    }
    if command == "experiment-save" {
        let experiment = crate::results::save_experiment_results(
            Path::new(required(values, "input")?),
            Path::new(required(values, "destination")?),
            values.get("archive").map(Path::new),
        )
        .map_err(|error| format!("experiment publication refused: {error}"))?;
        return emit_json(values, &serde_json::to_value(experiment.native)?);
    }
    if command == "chart" {
        let library = values.get("methods-library").map(Path::new);
        let _runtime = library
            .map(crate::methods::configure_methods_runtime_for_source)
            .transpose()?;
        let format = values.get("format").map(|_| text_option(values, "format"));
        let input = read_json_transport(Path::new(required(values, "input")?))?;
        if let Some(path) = values.get("destination") {
            let (kind, bytes) = crate::charts::chart_output(&input, "auto")?;
            let path = Path::new(path).with_extension(kind);
            write_new(&path, &bytes)?;
            return emit_json(values, &json!(path));
        }
        let chart =
            crate::charts::chart_json(&input, format.transpose()?.unwrap_or("description"))?;
        return match values.get("output") {
            Some(path) => write_new(Path::new(path), &chart),
            None => Ok(std::io::stdout().write_all(&chart)?),
        };
    }
    if command == "experiment-open" {
        let experiment =
            crate::results::open_experiment_results(Path::new(required(values, "input")?))
                .map_err(|error| format!("experiment validation refused: {error}"))?;
        return emit_json(values, &serde_json::to_value(experiment.native)?);
    }
    if command == "results-read" {
        let input = read_json_transport(Path::new(required(values, "input")?))?;
        let input: Value = serde_json::from_str(&input)?;
        let rows = match input.get("model") {
            Some(run) => crate::read_run::read_run(run, &input["request"])?,
            None => crate::results_read::read_results(&input["results"], &input["request"])?,
        };
        return emit_json(values, &json!({"rows": rows}));
    }
    if let ("pipeline-load", Some(path)) = (command, values.get("archive")) {
        if values.contains_key("input") {
            return Err("pipeline-load reads --input or --archive, not both".into());
        }
        let budget = N4aMemoryBudget::host_allocator();
        let archive = crate::n4a_file::open_n4a_file(Path::new(path), budget)?;
        return emit_json(values, &crate::n4a_owner_native::recipe_record(&archive)?);
    }
    if command.starts_with("pipeline-") || command.starts_with("native-multimodal-") {
        let record: Value =
            serde_json::from_str(&read_json_transport(Path::new(required(values, "input")?))?)?;
        let result = match command {
            "pipeline-retrain" | "native-multimodal-retrain" => {
                if record.get("mode").or(record.get("new_model")).is_some() {
                    return Err(format!(
                        "{command} fits every step again; a transfer needs a .n4a file"
                    )
                    .into());
                }
                if record.as_object().is_none_or(|fields| {
                    let beside = ["operands", "random_state"].iter();
                    let beside = beside.filter(|name| fields.contains_key(**name));
                    fields.len() != 2 + beside.filter(|_| command == "pipeline-retrain").count()
                        || !fields.contains_key("model")
                        || !fields.contains_key("dataset")
                }) {
                    return Err("native retrain requires exactly model and dataset".into());
                }
                let model = &record["model"];
                let library = Path::new(required(values, "methods-library")?);
                let run_id = text_option(values, "run-id")?;
                if command == "pipeline-retrain" {
                    crate::pipeline_workflow::retrain_pipeline(
                        model,
                        &record["dataset"],
                        record.get("operands"),
                        record.get("random_state"),
                        library,
                        run_id,
                    )?
                } else {
                    crate::multimodal_workflow::validate_multimodal(model)?;
                    crate::multimodal_workflow::run_multimodal(
                        &json!({"dataset":record["dataset"], "pipeline":model["config"]["pipeline"],
                            "source_policies":model["config"]["source_policies"]}),
                        library,
                        run_id,
                    )?
                }
            }
            "native-multimodal-run" => crate::multimodal_workflow::run_multimodal(
                &record,
                Path::new(required(values, "methods-library")?),
                text_option(values, "run-id")?,
            )?,
            "native-multimodal-predict" => crate::multimodal_workflow::predict_multimodal(
                &record,
                Path::new(required(values, "methods-library")?),
                text_option(values, "run-id")?,
            )?,
            "native-multimodal-load" => {
                crate::multimodal_workflow::validate_multimodal(&record)?;
                record
            }
            "pipeline-run" => {
                let source = match values.contains_key("source-id") {
                    true => text_option(values, "source-id")?,
                    false => "",
                };
                let library = Path::new(required(values, "methods-library")?);
                let run_id = text_option(values, "run-id")?;
                let run =
                    || crate::pipeline_workflow::run_pipeline(&record, source, library, run_id);
                match follower(values)? {
                    Some(follower) => crate::runs::watch(follower, run)?,
                    None => run()?,
                }
            }
            "pipeline-columns" => {
                let source = match values.contains_key("source-id") {
                    true => text_option(values, "source-id")?,
                    false => "",
                };
                let library = Path::new(required(values, "methods-library")?);
                crate::pipeline_workflow::pipeline_columns(&record, source, library)?
            }
            "pipeline-save" => {
                let destination = Path::new(required(values, "destination")?);
                let saved = crate::results::save_run(&record, destination)?;
                json!({"path": saved.path, "run_id": saved.run_id})
            }
            "pipeline-export" if !is_json(Path::new(required(values, "destination")?)) => {
                let path = model_file(Path::new(required(values, "destination")?))?;
                let budget = N4aMemoryBudget::host_allocator();
                let archive = crate::n4a_owner_native::recipe_archive(&record, budget)?;
                crate::results::publish_archive(&archive, &path)?;
                json!({"path": path, "archive_sha256": archive.receipt().container_sha256})
            }
            "pipeline-load" => {
                crate::pipeline_workflow::validate_pipeline(&record)?;
                record
            }
            "pipeline-export" | "native-multimodal-export" => {
                if command == "pipeline-export" {
                    crate::pipeline_workflow::validate_pipeline(&record)?;
                } else {
                    crate::multimodal_workflow::validate_multimodal(&record)?;
                }
                let path = Path::new(required(values, "destination")?);
                let parent = path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."));
                let mut file = tempfile::NamedTempFile::new_in(parent)?;
                let record = crate::run_states::complete(record)?;
                serde_json::to_writer(file.as_file_mut(), &record)?;
                file.as_file_mut().sync_all()?;
                file.persist(path)?;
                json!({"path":path})
            }
            "pipeline-explain" => {
                let mut request = record;
                if let Some(path) = values.get("archive") {
                    if request.get("model").is_some() {
                        return Err("give the model as --archive or in the input, not both".into());
                    }
                    let budget = N4aMemoryBudget::host_allocator();
                    let archive = crate::n4a_file::open_n4a_file(Path::new(path), budget)?;
                    let model = crate::n4a_owner_native::recipe_record(&archive)?;
                    let fields = request.as_object_mut();
                    let fields = fields.ok_or("the input of pipeline-explain is an object")?;
                    fields.insert("model".into(), model);
                }
                crate::pipeline_workflow::explain_pipeline(
                    &request,
                    Path::new(required(values, "methods-library")?),
                    text_option(values, "run-id")?,
                )?
            }
            "pipeline-trained-on" => {
                json!({"trained_on": crate::pipeline_workflow::trained_on(&record)?})
            }
            "pipeline-predict" => crate::pipeline_workflow::predict_pipeline(
                &record,
                Path::new(required(values, "methods-library")?),
                text_option(values, "run-id")?,
            )?,
            _ => unreachable!(),
        };
        if command.ends_with("-run") || command.ends_with("-retrain") {
            // The hosts show the error stream of a command that worked.
            let targets = result["target_models"].as_array().into_iter().flatten();
            let runs = result["runs"].as_array().into_iter().flatten();
            let warnings = targets
                .map(|target| &target["model"])
                .chain(runs)
                .chain([&result])
                .flat_map(|model| {
                    let results = &model["results"]["manifest"]["run"];
                    [&model["training_outcome"]["warnings"], &results["warnings"]]
                })
                .chain([&result["warnings"]])
                .filter_map(Value::as_array)
                .flatten()
                .filter_map(Value::as_str)
                .collect::<std::collections::BTreeSet<_>>();
            for warning in warnings {
                eprintln!("{warning}");
            }
        }
        return emit_json(values, &result);
    }
    if command == "workflow-run" {
        return workflow_run(values);
    }
    if command == "workflow-predict" {
        return workflow_predict(values, false);
    }
    if matches!(command, "dataset-normalize" | "dataset-u07-sources") {
        let input = read_json_transport(Path::new(required(values, "input")?))?;
        let raw: Value = serde_json::from_str(&input)?;
        let normalized = if command == "dataset-normalize" {
            nirs4all_io_crate::core::public_dataset::normalize_dataset(&raw)
        } else {
            nirs4all_io_crate::core::public_dataset::u07_sources(&raw)
        }
        .map_err(|error| format!("IO dataset validation refused: {error}"))?;
        let output = serde_json::to_vec_pretty(&normalized)?;
        if let Some(path) = values.get("output") {
            write_new(Path::new(path), &output)?;
        } else {
            std::io::stdout().write_all(&output)?;
        }
        return Ok(());
    }
    // Container dispatch, size limits, closure and raw hashes are validated by
    // the owning Core loader before any host process or member output exists.
    let archive = open_native_package(
        Path::new(required(values, "archive")?),
        selected_native_entry(values)?,
        memory_budget(values)?,
    )?;
    let view = validated_view(&archive)?;
    if command == "inspect" {
        let manifest = archive.manifest();
        let output = serde_json::to_vec_pretty(&json!({
            "schema_version": 1, "archive": view, "manifest": manifest,
        }))?;
        if let Some(path) = values.get("output") {
            write_new(Path::new(path), &output)?;
        } else {
            std::io::stdout().write_all(&output)?;
        }
        return Ok(());
    }
    ensure_archive_identity(&view, required(values, "expected-archive-sha256")?)?;
    if command == "replay-methods" {
        return replay_methods(&archive, &view, values);
    }
    if command == "read-member" {
        let member = required(values, "member")?
            .to_str()
            .ok_or("member path must be UTF-8")?;
        let bytes = archive.member(member)?;
        return write_new(Path::new(required(values, "output")?), bytes);
    }
    let (native_command, package) = if archive.reference().schema_version() == 2 {
        (
            "run-process-loaded-predictor-replay",
            archive.portable_predictor_package()?,
        )
    } else {
        (
            "run-process-loaded-refit-replay",
            archive.portable_refit_package()?,
        )
    };
    // These are transport files, not an alternate persisted package: preserve
    // the exact signed content, and remove them on success and on every refusal.
    let temporary = tempfile::tempdir()?;
    let package_path = temporary.path().join("package.json");
    write_new(&package_path, &package)?;
    let mut process = Command::new(required(values, "dag-cli")?);
    process
        .arg(native_command)
        .arg("--package")
        .arg(&package_path);
    for key in [
        "request",
        "envelopes",
        "trusted-controllers",
        "adapter",
        "output",
        "outcome-id",
        "run-id",
    ] {
        process.arg(format!("--{key}")).arg(required(values, key)?);
    }
    if let Some(timeout) = values.get("process-timeout-ms") {
        process.arg("--process-timeout-ms").arg(timeout);
    }
    let status = process.status()?;
    if !status.success() {
        return Err(format!("native DAG-ML replay refused: {status}").into());
    }
    Ok(())
}

fn procedure_charts_run(values: &BTreeMap<String, OsString>) -> Result<()> {
    use crate::{run_procedure_charts, ProcedureChartRecipe, ProcedureChartSource};

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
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

    let request: Request =
        serde_json::from_str(&read_json_transport(Path::new(required(values, "input")?))?)?;
    let matrix = std::fs::read(Path::new(required(values, "matrix")?))?;
    if request
        .sample_ids
        .len()
        .checked_mul(request.cols)
        .and_then(|len| len.checked_mul(8))
        != Some(matrix.len())
    {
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
    preflight_methods_archive_v2_library(library, sha)?;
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

fn multimodal_replay_inputs(values: &BTreeMap<String, OsString>) -> Result<()> {
    let archive = selected_native_archive(Path::new(required(values, "archive")?), values)?;
    let package = archive.predictor_package()?.clone();
    let input: Value =
        serde_json::from_str(&read_json_transport(Path::new(required(values, "input")?))?)?;
    let mut current = nirs4all_io_crate::core::public_dataset::multimodal_runtime_input(&input)
        .map_err(|error| format!("IO raw cohort validation refused: {error}"))?;
    let package_value = serde_json::to_value(&package)?;
    let saved = package_value
        .pointer("/effective_plan/graph_plan/graph/nodes/0/operator/source_schemas")
        .ok_or("multimodal archive has no fitted source schemas")?;
    // IO owns logical schema compatibility. Preserve the exact fitted native
    // descriptors after validation, including archives made by older hosts.
    current["source_schemas"] = nirs4all_io_crate::core::public_dataset::compatible_source_schemas(
        &current["source_schemas"],
        saved,
    )
    .map_err(|error| format!("IO source schema compatibility refused: {error}"))?;
    let mut prepared =
        crate::methods_contracts::multimodal_replay_inputs::prepare_multimodal_replay(
            &package, &current,
        )?;
    let view = serde_json::to_value(archive_v2_view(&archive)?)?;
    prepared["archive_sha256"] = view["archive_sha256"].clone();
    if let Some(path) = values.get("workdir") {
        let path = Path::new(path);
        // A fresh directory preserves every native contract as exact JSON.
        std::fs::create_dir(path)?;
        let directory = std::fs::canonicalize(path)?;
        prepared["config"]["audit_path"] = json!(directory.join("lifecycle.jsonl"));
        for (key, filename) in [
            ("request", "request.json"),
            ("envelopes", "envelopes.json"),
            ("trusted_controllers", "trusted-controllers.json"),
            ("config", "config.json"),
        ] {
            write_new(
                &directory.join(filename),
                &serde_json::to_vec_pretty(&prepared[key])?,
            )?;
        }
    }
    emit_json(values, &prepared)
}

fn workflow_load(values: &BTreeMap<String, OsString>) -> Result<()> {
    let path = Path::new(required(values, "archive")?);
    let archive = selected_native_archive(path, values)?;
    let view = serde_json::to_value(archive_v2_view(&archive)?)?;
    let package = archive.predictor_package()?.clone();
    let outcome = archive.training_outcome()?.clone();
    if outcome.outcome_fingerprint != package.training_outcome.outcome_fingerprint {
        return Err("workflow outcome and signed package disagree".into());
    }
    let config = crate::dense_regression_workflow_config(&package)?;
    emit_json(
        values,
        &json!({
            "schema": "nirs4all.workflow.v1", "run_id": outcome.run_id,
            "winner_variant_id": outcome.selected_variant_id, "training_outcome": outcome,
            "model_archive": std::fs::canonicalize(path)?,
            "archive_id": view["archive_id"], "archive_sha256": view["archive_sha256"],
            "config": config,
        }),
    )
}

/// Numeric storage the IO owner selected for the trained feature source.
fn feature_numeric_storage(
    dataset: &nirs4all_io_crate::core::materialize::DatasetPackage,
    source_id: &str,
) -> Result<&'static str> {
    use nirs4all_io_crate::core::materialize::PayloadBlock;
    dataset
        .partitions
        .values()
        .flat_map(|partition| &partition.payloads)
        .find_map(|(_, block)| match block {
            PayloadBlock::FeatureMatrix(features) if features.source_id == source_id => {
                Some(features.matrix.precision.dtype.dtype())
            }
            _ => None,
        })
        .ok_or_else(|| "IO dataset package has no feature matrix for the trained source".into())
}

fn training_result_view(values: &BTreeMap<String, OsString>) -> Result<()> {
    let path = Path::new(required(values, "archive")?);
    let archive = selected_native_archive(path, values)?;
    let package = archive.predictor_package()?.clone();
    let outcome = archive.training_outcome()?.clone();
    if outcome.outcome_fingerprint != package.training_outcome.outcome_fingerprint {
        return Err("native result outcome differs from the archived predictor".into());
    }
    let regression = outcome.outputs.iter().all(|output| {
        output.binding.prediction_kind == dag_ml_core::PredictionKind::RegressionPoint
    });
    let predictions = crate::result_projection::project_training_predictions(
        &outcome,
        outcome.effective_plan.id.as_str(),
        if regression {
            "regression"
        } else {
            "classification"
        },
    )?;
    let mut view = json!({
            "schema": "nirs4all.result-view.v1", "run_id": outcome.run_id,
            "training_outcome_fingerprint": outcome.outcome_fingerprint,
            "winner_variant_id": outcome.selected_variant_id, "score_set": outcome.score_set,
            "predictions": predictions, "model_archive": std::fs::canonicalize(path)?,
            "validation_level": "native_model_projection", "label_provenance": "transport_only",
    });
    // The class numbers of the rows are positions in this list.
    let classes = &package.output_bindings[0].class_labels;
    if classes.iter().any(|names| !names.is_empty()) {
        view["class_labels"] = crate::pipeline_workflow::listed_classes(classes);
    }
    emit_json(values, &view)
}

fn workflow_run(values: &BTreeMap<String, OsString>) -> Result<()> {
    let destinations = training_destinations(values)?;
    let archive_temporary = tempfile::tempdir_in(
        destinations
            .archive
            .parent()
            .ok_or("missing archive parent")?,
    )?;
    let archive_stage = archive_temporary.path().join("model.n4a");
    let record: Value =
        serde_json::from_str(&read_json_transport(Path::new(required(values, "input")?))?)?;
    let source_id = text_option(values, "source-id")?;
    let components: Vec<u32> = serde_json::from_str(text_option(values, "components")?)?;
    let preprocessing_name = values
        .get("preprocessing")
        .map(|value| value.to_str().ok_or("preprocessing must be UTF-8"))
        .transpose()?
        .unwrap_or("snv_savgol");
    let preprocessing = match preprocessing_name {
        "raw" => DenseRegressionPreprocessing::Raw,
        "snv_savgol" => DenseRegressionPreprocessing::SnvSavitzkyGolay,
        _ => return Err("workflow preprocessing must be raw or snv_savgol".into()),
    };
    let dataset =
        nirs4all_io_crate::core::public_dataset::dense_dataset_package(&record, source_id)
            .map_err(|error| format!("IO dataset validation refused: {error}"))?;
    let numeric_storage = feature_numeric_storage(&dataset, source_id)?;
    let library = std::fs::canonicalize(Path::new(required(values, "methods-library")?))?;
    let outcome = run_dense_regression_workflow(DenseRegressionWorkflowRequest {
        dataset: &dataset,
        source_id,
        components: &components,
        preprocessing,
        methods_library_path: &library,
        archive_path: &archive_stage,
        run_id: text_option(values, "run-id")?,
    })
    .map_err(|error| format!("native workflow refused: {error}"))?;
    let config = json!({"source_id": source_id, "components": components, "preprocessing": preprocessing_name});
    let results = staged_results(
        &outcome.training,
        &dataset,
        source_id,
        destinations.results.as_deref(),
    )?;
    let mut published = PublishedTrainingOutputs::publish(
        &archive_stage,
        results.as_ref().map(|(_, path)| path.as_path()),
        &destinations,
    )?;
    emit_json(
        values,
        &json!({
            "schema": "nirs4all.workflow.v1", "run_id": outcome.training.run_id,
            "winner_variant_id": outcome.training.selected_variant_id, "training_outcome": outcome.training,
            "model_archive": destinations.archive, "archive_id": outcome.archive.archive_id(),
            "archive_sha256": outcome.archive.archive_sha256(), "native_results_dir": destinations.results,
            "config": config,
            "numeric_storage": numeric_storage,
        }),
    )?;
    published.committed = true;
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowPredictInput {
    sample_ids: Vec<String>,
    x: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UncertaintyDatasetInput {
    dataset: Value,
    source_id: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ConformalPredictInput {
    Dataset(UncertaintyDatasetInput),
    Positional(WorkflowPredictInput),
}

fn workflow_predict(values: &BTreeMap<String, OsString>, conformal: bool) -> Result<()> {
    let input_json = read_json_transport(Path::new(required(values, "input")?))?;
    let archive = selected_native_archive(Path::new(required(values, "archive")?), values)?;
    let (input, diagnostics) = if conformal {
        let input: ConformalPredictInput = serde_json::from_str(&input_json)?;
        let cohort = match &input {
            ConformalPredictInput::Dataset(input) => {
                crate::conformal::UncertaintyCohortInput::Dataset {
                    record: &input.dataset,
                    source_id: input.source_id.as_deref(),
                }
            }
            ConformalPredictInput::Positional(input) => {
                crate::conformal::UncertaintyCohortInput::Positional {
                    x: &input.x,
                    sample_ids: &input.sample_ids,
                }
            }
        };
        let resolved = crate::conformal::resolve_uncertainty_cohort(&archive, cohort)?;
        (
            WorkflowPredictInput {
                sample_ids: resolved.sample_ids,
                x: resolved.x,
            },
            resolved.diagnostics,
        )
    } else {
        (
            serde_json::from_str::<WorkflowPredictInput>(&input_json)?,
            BTreeMap::new(),
        )
    };
    let hash = values
        .get("methods-library-sha256")
        .map(|value| value.to_str().ok_or("Methods hash must be UTF-8"))
        .transpose()?;
    let request = crate::native_methods_replay::matrix_request(
        &archive,
        input.sample_ids,
        input.x,
        Path::new(required(values, "methods-library")?),
        hash,
        text_option(values, "run-id")?,
        diagnostics,
    )?;
    if conformal {
        let package = archive.predictor_package()?;
        if package.execution_bundle.native_hpo_resume_state.is_some()
            || crate::methods_contracts::is_browser_role_package(package)
        {
            let presentation = crate::native_methods_replay::predict_tuning_archive_v2_calibrated(
                &archive, request,
            )?;
            return emit_json(values, &presentation);
        }
        let presentation =
            crate::predict_methods_archive_v2_matrix_conformal_presentation_v2(&archive, request)?;
        return emit_json(values, &serde_json::to_value(presentation)?);
    }
    let predicted = crate::native_methods_replay::replay_matrix(&archive, request)?;
    emit_json(values, &serde_json::to_value(predicted)?)
}

fn conformal_calibrate(values: &BTreeMap<String, OsString>) -> Result<()> {
    let mut publication_values = values.clone();
    publication_values.insert("archive".into(), required(values, "destination")?.clone());
    let destinations = training_destinations(&publication_values)?;
    let temporary = tempfile::tempdir_in(
        destinations
            .archive
            .parent()
            .ok_or("missing calibration parent")?,
    )?;
    let archive_stage = temporary.path().join("calibrated.n4a");
    let record: Value =
        serde_json::from_str(&read_json_transport(Path::new(required(values, "input")?))?)?;
    let source_id = text_option(values, "source-id")?;
    let library = std::fs::canonicalize(Path::new(required(values, "methods-library")?))?;
    let mut result = crate::conformal::calibrate_archive_selected(
        crate::conformal::CalibrateArchiveRequest {
            model_archive: Path::new(required(values, "archive")?),
            calibration_record: &record,
            source_id: Some(source_id),
            methods_library_path: &library,
            archive_path: &archive_stage,
            run_id: text_option(values, "run-id")?,
            coverages: serde_json::from_str(text_option(values, "coverages")?)?,
            small_sample_policy: serde_json::from_str(text_option(values, "small-sample-policy")?)?,
        },
        selected_native_entry(values)?,
        memory_budget(values)?,
    )?;
    let mut published = PublishedTrainingOutputs::publish(&archive_stage, None, &destinations)?;
    result["model_archive"] = json!(destinations.archive);
    emit_json(values, &result)?;
    published.committed = true;
    Ok(())
}

fn tuning_run(values: &BTreeMap<String, OsString>) -> Result<()> {
    let destinations = training_destinations(values)?;
    let archive_temporary = tempfile::tempdir_in(
        destinations
            .archive
            .parent()
            .ok_or("missing archive parent")?,
    )?;
    let archive_stage = archive_temporary.path().join("model.n4a");
    let record: Value =
        serde_json::from_str(&read_json_transport(Path::new(required(values, "input")?))?)?;
    let source_id = text_option(values, "source-id")?;
    let dataset =
        nirs4all_io_crate::core::public_dataset::dense_dataset_package(&record, source_id)?;
    let library = std::fs::canonicalize(Path::new(required(values, "methods-library")?))?;
    let sampler: dag_ml_core::HpoSampler =
        serde_json::from_value(json!(text_option(values, "sampler")?))?;
    let metric = match text_option(values, "metric")? {
        "rmse" => dag_ml_core::RegressionMetricKind::Rmse,
        "mae" => dag_ml_core::RegressionMetricKind::Mae,
        "r2" => dag_ml_core::RegressionMetricKind::R2,
        _ => return Err("tuning metric must be rmse, mae or r2".into()),
    };
    let outcome = crate::tuning::run_dense_tuning(crate::tuning::DenseTuningRequest {
        dataset: &dataset,
        source_id,
        trials: text_option(values, "trials")?.parse()?,
        seed: text_option(values, "seed")?.parse()?,
        sampler,
        metric,
        methods_library_path: &library,
        checkpoint_archive: values.get("checkpoint-archive").map(Path::new),
        archive_path: &archive_stage,
        run_id: text_option(values, "run-id")?,
    })?;
    let results = staged_results(
        &outcome.training,
        &dataset,
        source_id,
        destinations.results.as_deref(),
    )?;
    let mut published = PublishedTrainingOutputs::publish(
        &archive_stage,
        results.as_ref().map(|(_, path)| path.as_path()),
        &destinations,
    )?;
    emit_json(
        values,
        &json!({"schema": "nirs4all.tuning.v1", "training_outcome": outcome.training,
        "model_archive": destinations.archive, "native_results_dir": destinations.results,
        "archive_sha256": outcome.archive.archive_sha256()}),
    )?;
    published.committed = true;
    Ok(())
}

fn tuning_load(values: &BTreeMap<String, OsString>) -> Result<()> {
    let path = Path::new(required(values, "archive")?);
    let archive = selected_native_archive(path, values)?;
    let package = archive.predictor_package()?.clone();
    if package.execution_bundle.native_hpo_resume_state.is_none() {
        return Err("archive has no native tuning checkpoint".into());
    }
    let training = archive.training_outcome()?.clone();
    if training.outcome_fingerprint != package.training_outcome.outcome_fingerprint {
        return Err("tuning archive outcome differs from its package".into());
    }
    let template = serde_json::to_value(&package.template)?;
    let descriptor = &template["campaign"]["metadata"]["native_hpo_operation"];
    let source_id = template["campaign"]["data_bindings"]["model:pls"][0]["source_ids"][0]
        .as_str()
        .ok_or("missing native tuning source")?;
    if !descriptor.is_object() {
        return Err("missing native tuning descriptor".into());
    }
    let view = serde_json::to_value(archive_v2_view(&archive)?)?;
    emit_json(
        values,
        &json!({"schema": "nirs4all.tuning.v1", "training_outcome": training,
        "model_archive": std::fs::canonicalize(path)?, "archive_sha256": view["archive_sha256"],
        "config": {"source_id": source_id, "trials": descriptor["trials"],
            "seed": descriptor["study"]["optimizer"]["seed"],
            "sampler": descriptor["study"]["optimizer"]["sampler"],
            "metric": descriptor["study"]["optimizer"]["metric"]}}),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RobustnessInput {
    #[serde(default)]
    sample_ids: Vec<String>,
    #[serde(default)]
    x: Vec<Vec<f64>>,
    dataset: Option<Value>,
    source_id: Option<String>,
    truth: Vec<Vec<f64>>,
    scenarios: Vec<dag_ml_core::public_robustness::FrozenRobustnessScenario>,
}

fn robustness(values: &BTreeMap<String, OsString>) -> Result<()> {
    let input: RobustnessInput =
        serde_json::from_str(&read_json_transport(Path::new(required(values, "input")?))?)?;
    let library = std::fs::canonicalize(Path::new(required(values, "methods-library")?))?;
    let mut bytes = Vec::new();
    File::open(&library)?
        .take(64 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 64 * 1024 * 1024 {
        return Err("Methods library exceeds identity budget".into());
    }
    let digest = format!("{:x}", Sha256::digest(bytes));
    let archive = selected_native_archive(Path::new(required(values, "archive")?), values)?;
    let result = crate::robustness::robustness_archive_loaded(
        crate::robustness::FrozenRobustnessRequest {
            archive_path: Path::new(required(values, "archive")?),
            methods_library_path: &library,
            methods_library_sha256: &digest,
            sample_ids: input.sample_ids,
            x: input.x,
            dataset: input.dataset.as_ref(),
            source_id: input.source_id.as_deref(),
            truth: input.truth,
            scenarios: input.scenarios,
            run_id: text_option(values, "run-id")?,
        },
        &archive,
    )?;
    emit_json(values, &result)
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
        "n4a-inspect" => n4a_inspect(values, budget),
        "n4a-write" => n4a_write(values, budget),
        "n4a-read" => n4a_read(values, budget),
        "n4a-produce" => n4a_produce(values, budget),
        "n4a-predict" => n4a_predict(values, budget),
        "n4a-retrain" => n4a_retrain(values, budget),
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

fn bool_option(values: &BTreeMap<String, OsString>, key: &str) -> Result<bool> {
    match values.get(key).map(|value| value.to_str()) {
        None => Ok(false),
        Some(Some("true")) => Ok(true),
        Some(Some("false")) => Ok(false),
        Some(_) => Err(format!("--{key} must be true or false").into()),
    }
}

/// Open the canonical V1 container as a file handle: only metadata stays in
/// memory. A legacy Archive V2/V3 is refused here by the container reader.
fn open_canonical_archive(
    values: &BTreeMap<String, OsString>,
    budget: N4aMemoryBudget,
) -> Result<N4aFile> {
    Ok(open_n4a_file(
        Path::new(required(values, "archive")?),
        budget,
    )?)
}

fn require_expected_sha(container: &N4aFile, expected: &OsString) -> Result<()> {
    ensure_archive_identity(
        &json!({"archive_sha256": container.receipt().container_sha256}),
        expected,
    )
}

fn n4a_inspect(values: &BTreeMap<String, OsString>, budget: N4aMemoryBudget) -> Result<()> {
    let container = open_canonical_archive(values, budget)?;
    if let Some(expected) = values.get("expected-archive-sha256") {
        require_expected_sha(&container, expected)?;
    }
    // The shared owner-neutral view loads no Methods runtime and grants no operation.
    let mut report = n4a_container_view(&container);
    if let Some(object) = report.as_object_mut() {
        object.insert("operation".into(), json!("n4a-inspect"));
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
        require_expected_sha(base, expected)?;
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
    let destinations = TrainingDestinations {
        archive: destination.clone(),
        results: None,
    };
    let mut published = PublishedTrainingOutputs::publish(&stage, None, &destinations)?;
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
    )?;
    published.committed = true;
    Ok(())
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
        require_expected_sha(&container, expected)?;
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
    let owned = staged_training_inventory(stage_directory.path(), &directory)?;
    crate::publish_directory_noreplace(stage_directory.path(), &directory)?;
    let mut published = PublishedTrainingOutputs {
        owned,
        committed: false,
    };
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
    )?;
    published.committed = true;
    Ok(())
}

/// Write the owner's sealed bytes once, publish them without replacing an
/// existing file, then emit the report. A failed emit rolls the archive back.
fn publish_production(
    operation: &str,
    values: &BTreeMap<String, OsString>,
    destinations: &TrainingDestinations,
    container: &OwnedN4a,
    context: Value,
) -> Result<()> {
    let receipt = container.receipt();
    let stage_directory = tempfile::tempdir_in(
        destinations
            .archive
            .parent()
            .ok_or("missing archive parent")?,
    )?;
    let stage = stage_directory.path().join("model.n4a");
    write_new(&stage, container.archive_bytes())?;
    let mut published = PublishedTrainingOutputs::publish(&stage, None, destinations)?;
    let mut report = json!({
        "operation": operation,
        "archive": destinations.archive,
        "archive_sha256": receipt.container_sha256,
        "byte_length": receipt.byte_length,
        "container_id": container.manifest().container_id,
        "entrypoints": container
            .manifest()
            .entrypoints
            .iter()
            .map(|entry| entry.id.as_str())
            .collect::<Vec<_>>(),
    });
    if let (Some(report), Value::Object(context)) = (report.as_object_mut(), context) {
        report.extend(context);
    }
    emit_json(values, &report)?;
    published.committed = true;
    Ok(())
}

fn n4a_produce(values: &BTreeMap<String, OsString>, budget: N4aMemoryBudget) -> Result<()> {
    let destinations = training_destinations(values)?;
    let record = read_budgeted(Path::new(required(values, "input")?), budget, "record")?;
    let recipe_text = String::from_utf8(read_budgeted(
        Path::new(required(values, "recipe")?),
        budget,
        "recipe",
    )?)
    .map_err(|error| format!("recipe is not UTF-8: {error}"))?;
    // The owner parses and validates the recipe; this transport only forwards it.
    let recipe = parse_native_recipe_json(&recipe_text, budget)?;
    let source_id = text_option(values, "source-id")?;
    let run_id = text_option(values, "run-id")?;
    let embed = bool_option(values, "embed-training-record")?;
    let request = NativeProduceRequest {
        record: &record,
        source_id,
        recipe: &recipe,
        runtime: NativeRuntime {
            library: Path::new(required(values, "methods-library")?),
            expected_sha256: text_option(values, "methods-library-sha256")?,
        },
        run_id,
        container_id: text_option(values, "container-id")?,
        embed_training_record: embed,
        memory_budget: budget,
    };
    // Declared outputs: a fixed model without score, so without training outcome.
    let names: Option<Vec<String>> = values
        .contains_key("prediction-names")
        .then(|| serde_json::from_str(text_option(values, "prediction-names")?).map_err(Into::into))
        .transpose()
        .map_err(|error: Box<dyn Error>| format!("prediction-names: {error}"))?;
    let (container, outcome) = match &names {
        Some(names) => (produce_unscored_n4a_native(request, names)?, Value::Null),
        None => {
            let production = produce_n4a_native_with_view(request)?;
            let outcome = serde_json::to_value(&production.training.outcome)?;
            (production.container, outcome)
        }
    };
    let mut context = json!({
        "training_source_id": source_id, "training_outcome": outcome,
        "run_id": run_id, "source_id": source_id, "embed_training_record": embed,
    });
    if let Some(names) = names {
        context["prediction_names"] = json!(names);
    }
    publish_production("n4a-produce", values, &destinations, &container, context)
}

/// Reorder the replay rows into the physical record order exactly once.
/// The physical IDs must be unique and the replay IDs must be the same set;
/// any missing, extra or repeated ID is refused instead of guessed.
fn align_rows_by_id(
    physical: &[String],
    replay_ids: &[String],
    rows: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    if replay_ids.len() != rows.len() {
        return Err("prediction alignment refused: replay IDs and rows differ in count".into());
    }
    if physical.len() != replay_ids.len() {
        return Err(format!(
            "prediction alignment refused: {} physical samples but {} replay rows",
            physical.len(),
            replay_ids.len()
        )
        .into());
    }
    let mut position = BTreeMap::new();
    for (index, id) in replay_ids.iter().enumerate() {
        if position.insert(id.as_str(), index).is_some() {
            return Err(format!("prediction alignment refused: replay repeats `{id}`").into());
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut aligned = Vec::with_capacity(physical.len());
    for id in physical {
        if !seen.insert(id.as_str()) {
            return Err(
                format!("prediction alignment refused: physical order repeats `{id}`").into(),
            );
        }
        let index = position
            .get(id.as_str())
            .ok_or_else(|| format!("prediction alignment refused: replay has no row for `{id}`"))?;
        aligned.push(rows[*index].clone());
    }
    Ok(aligned)
}

/// Extract the single output/block of a serialized replay and align it.
/// Returns target names, target units (from the owner output binding) and the
/// rows in physical sample order. The replay value itself is never modified.
fn aligned_prediction(
    replay: &Value,
    physical: &[String],
) -> Result<(Vec<String>, Value, Vec<Vec<f64>>)> {
    let outputs = replay["outputs"]
        .as_array()
        .ok_or("prediction alignment refused: replay has no outputs")?;
    let [output] = outputs.as_slice() else {
        return Err(format!(
            "prediction alignment refused: exactly one replay output is required, found {}",
            outputs.len()
        )
        .into());
    };
    let ids_and_rows = |block: &Value| -> Result<(Vec<String>, Vec<Vec<f64>>)> {
        Ok((
            serde_json::from_value(block["sample_ids"].clone())?,
            serde_json::from_value(block["values"].clone())?,
        ))
    };
    // An unscored model: its outputs have names of their own and no target unit.
    if let Some(block) = output.get("prediction") {
        let names: Vec<String> = serde_json::from_value(block["target_names"].clone())?;
        let (ids, rows) = ids_and_rows(block)?;
        let units = json!(vec![Value::Null; names.len()]);
        return Ok((names, units, align_rows_by_id(physical, &ids, &rows)?));
    }
    let blocks = output["predictions"]
        .as_array()
        .ok_or("prediction alignment refused: replay output has no prediction blocks")?;
    let [block] = blocks.as_slice() else {
        return Err(format!(
            "prediction alignment refused: exactly one prediction block is required, found {}",
            blocks.len()
        )
        .into());
    };
    let target_names: Vec<String> =
        serde_json::from_value(output["binding"]["target_names"].clone())?;
    let units = output["binding"]["target_units"].clone();
    if units
        .as_array()
        .is_none_or(|units| units.len() != target_names.len())
    {
        return Err("prediction alignment refused: target units do not match target names".into());
    }
    let block_names: Vec<String> =
        serde_json::from_value(block["target_names"].clone()).unwrap_or_default();
    if !block_names.is_empty() && block_names != target_names {
        return Err("prediction alignment refused: block and binding target names differ".into());
    }
    let (ids, rows) = ids_and_rows(block)?;
    if rows.iter().any(|row| row.len() != target_names.len()) {
        return Err("prediction alignment refused: row width differs from target names".into());
    }
    Ok((
        target_names,
        units,
        align_rows_by_id(physical, &ids, &rows)?,
    ))
}

fn n4a_predict(values: &BTreeMap<String, OsString>, budget: N4aMemoryBudget) -> Result<()> {
    let file = open_canonical_archive(values, budget)?;
    require_expected_sha(&file, required(values, "expected-archive-sha256")?)?;
    // Owner actions take memory: this one read verifies the bytes it returns.
    let container = file.into_owned(budget)?;
    let external = values
        .get("input")
        .map(|path| read_budgeted(Path::new(path), budget, "record"))
        .transpose()?;
    let entrypoint = text_option(values, "entrypoint")?;
    let source_id = text_option(values, "source-id")?;
    let partition = text_option(values, "partition")?;
    let request = NativeActionRequest {
        entrypoint,
        input: match &external {
            Some(bytes) => NativeInput::External(bytes),
            None => NativeInput::Stored,
        },
        source_id,
        partition,
        schema_policy: NativeSchemaPolicy::RequireTrainingSchema,
        request_id: text_option(values, "request-id")?,
        run_id: text_option(values, "run-id")?,
        memory_budget: budget,
        runtime: NativeRuntime {
            library: Path::new(required(values, "methods-library")?),
            expected_sha256: text_option(values, "methods-library-sha256")?,
        },
    };
    // Replay and receipt are serialized once and emitted unchanged.
    let prediction = predict_n4a_model(&container, request)?;
    let replay = prediction.replay_json()?;
    let receipt = serde_json::to_value(&prediction.receipt)?;
    let (target_names, target_units, aligned) =
        aligned_prediction(&replay, &prediction.sample_ids)?;
    let names = crate::pipeline_workflow::class_names(
        &replay,
        &prediction.sample_ids,
        &prediction.class_labels,
    )?;
    let mut report = json!({
            "operation": "n4a-predict",
            "archive_sha256": container.receipt().container_sha256,
            "entrypoint": entrypoint,
            "input_mode": if external.is_some() { "external" } else { "stored" },
            "source_id": source_id,
            "partition": partition,
            "row_order": "physical_record",
            "sample_ids": prediction.sample_ids,
            "target_names": target_names,
            "target_units": target_units,
            "values": aligned,
            "replay": replay,
            "receipt": receipt,
    });
    report.as_object_mut().unwrap().extend(names);
    emit_json(values, &report)
}

/// Retraining is owned by Core/DAG: the owner obtains the source ID and the
/// validated stored recipe from the source container and performs one
/// production. This transport has no source-ID or recipe option and no
/// training loop of its own.
fn n4a_retrain(values: &BTreeMap<String, OsString>, budget: N4aMemoryBudget) -> Result<()> {
    // The new container goes to --destination; --archive is the source.
    let mut publication = values.clone();
    publication.insert("archive".into(), required(values, "destination")?.clone());
    let destinations = training_destinations(&publication)?;
    let file = open_canonical_archive(values, budget)?;
    require_expected_sha(&file, required(values, "expected-archive-sha256")?)?;
    let source = file.into_owned(budget)?;
    let record = read_budgeted(Path::new(required(values, "input")?), budget, "record")?;
    let run_id = text_option(values, "run-id")?;
    let embed = bool_option(values, "embed-training-record")?;
    let mode = match values.get("mode") {
        Some(_) => text_option(values, "mode")?,
        None => "full",
    };
    let new_model = values
        .get("new-model")
        .map(|path| read_budgeted(Path::new(path), budget, "new model"))
        .transpose()?;
    let new_model = new_model.map(String::from_utf8).transpose()?;
    let retrained = retrain_n4a_native(
        &source,
        NativeRetrainRequest {
            random_state: None,
            mode: RetrainMode::parse(mode, new_model.as_deref(), budget)?,
            record: &record,
            runtime: NativeRuntime {
                library: Path::new(required(values, "methods-library")?),
                expected_sha256: text_option(values, "methods-library-sha256")?,
            },
            run_id,
            container_id: text_option(values, "container-id")?,
            embed_training_record: embed,
            memory_budget: budget,
        },
    )?;
    publish_production(
        "n4a-retrain",
        values,
        &destinations,
        &retrained.container,
        json!({
            "training_source_id": retrained.source_id,
            "training_outcome": retrained.outcome,
            "warnings": retrained.warnings,
            "run_id": run_id, "embed_training_record": embed,
            "source_archive_sha256": source.receipt().container_sha256,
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
    fn predictor_wire_requires_one_name_and_flat_bytes_before_hydration() {
        let envelope = json!({
            "schema": "nirs4all.multimodal-predictor.v1", "schema_version": 1,
            "recipe": {}, "source_schemas": {}, "target_names": ["protéine"], "state": [0, 255]
        });
        check_multimodal_predictor(&envelope.to_string()).unwrap();
        for (field, invalid) in [
            ("target_names", json!("y")),
            ("target_names", json!([["y"]])),
            ("target_names", json!(["  "])),
            ("target_names", json!([null])),
            ("state", json!([])),
            ("state", json!([[0, 255]])),
            ("state", json!([256])),
            ("state", json!([1.5])),
        ] {
            let mut value = envelope.clone();
            value[field] = invalid;
            assert!(check_multimodal_predictor(&value.to_string()).is_err());
        }
    }

    #[test]
    fn portable_split_cannot_be_overwritten_by_a_duplicate_key() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("request.json");
        let output = dir.path().join("plan.json");
        let recipe = r#"{"pipeline":[{"class":"n4m.KennardStone","params":{"test_size":0,"test_\u0073ize":0.25}},{"model":{"class":"n4m.PLS"}}]}"#;
        std::fs::write(
            &input,
            format!(r#"{{"schema_version":1,"definition":{recipe}}}"#),
        )
        .unwrap();
        let error = execute_archive_command([
            "portable-pipeline-plan".into(),
            "--input".into(),
            input.into_os_string(),
            "--output".into(),
            output.clone().into_os_string(),
        ])
        .unwrap_err();
        assert!(error.to_string().contains("duplicate object key"));
        assert!(!output.exists());
        assert!(crate::portable_execution::decode_definition(recipe)
            .unwrap_err()
            .contains("duplicate object key"));
    }

    #[test]
    fn portable_yaml_definition_is_explicit_and_exclusive() {
        let directory = tempfile::tempdir().unwrap();
        let input = directory.path().join("request.yaml");
        let recipe = directory.path().join("recipe.json");
        let output = directory.path().join("result");
        let invoke = |command: &str| {
            execute_archive_command([
                command.into(),
                "--input".into(),
                input.clone().into_os_string(),
                "--definition-yaml".into(),
                recipe.clone().into_os_string(),
                "--output".into(),
                output.clone().into_os_string(),
            ])
        };
        let definition = json!({"name":"protéine","pipeline":[{"model":{"class":"n4m.PLS"}}]});
        let request = json!({"schema_version":1,"definition":definition});
        std::fs::write(&input, r#"{"schema_version":1}"#).unwrap();
        std::fs::write(
            &recipe,
            "name: protéine\npipeline:\n  - model: {class: n4m.PLS}",
        )
        .unwrap();
        for (command, expected) in [
            (
                "portable-pipeline-plan",
                crate::portable_execution::plan(&request),
            ),
            (
                "portable-pipeline-expand",
                crate::portable_execution::expand(&request),
            ),
        ] {
            invoke(command).unwrap();
            let actual: Value = serde_json::from_slice(&std::fs::read(&output).unwrap()).unwrap();
            assert_eq!(actual, expected.unwrap());
            std::fs::remove_file(&output).unwrap();
        }
        for value in [Value::Null, definition] {
            std::fs::write(
                &input,
                json!({"schema_version":1,"definition":value}).to_string(),
            )
            .unwrap();
            let error = invoke("portable-pipeline-run").unwrap_err().to_string();
            assert!(error.contains("cannot combine definition"), "{error}");
            assert!(!output.exists());
        }
        std::fs::write(&input, r#"{"schema_version":1}"#).unwrap();
        for (bytes, reason) in [
            (b"pipeline: [".as_slice(), "invalid --definition-yaml"),
            (&[0xff], "UTF-8"),
        ] {
            std::fs::write(&recipe, bytes).unwrap();
            let error = invoke("portable-pipeline-plan").unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
            assert!(!output.exists());
        }
    }

    #[test]
    fn portable_expand_command_is_pure_strict_and_preserves_core_json_key_order() {
        let directory = tempfile::tempdir().unwrap();
        let input = directory.path().join("expand.json");
        let output = directory.path().join("expanded.json");
        let request = r#"{"schema_version":1,"definition":{
            "description":"ordered","name":"echo","random_state":7,"pipeline":[
            {"_comment":{"z":1.0000000000000002,"a":[{},[]]}},
            {"branch":{"z_msc":[{"params":{},"class":"n4m.MSC"}],"a_snv":[{"class":"n4m.SNV"}]}},
            {"merge":"features"},
            {"_or_":[{"name":"terminal","_range_":[1,2,1],"model":{"params":{"scale":false},"class":"n4m.PLS"},"_comment":{"z":1,"a":2},"param":"n_components"}]}
        ]}}"#;
        std::fs::write(&input, request).unwrap();
        let args = vec![
            OsString::from("portable-pipeline-expand"),
            OsString::from("--input"),
            input.clone().into_os_string(),
            OsString::from("--output"),
            output.clone().into_os_string(),
        ];
        execute_archive_command(args.clone()).unwrap();
        let result: Value = serde_json::from_slice(&std::fs::read(&output).unwrap()).unwrap();
        assert_eq!(result.as_object().unwrap().len(), 2);
        assert_eq!(result["schema_version"], 1);
        let definitions = result["definitions"].as_array().unwrap();
        assert_eq!(definitions.len(), 2);
        let original: Value = serde_json::from_str(request).unwrap();
        for (index, definition) in definitions.iter().enumerate() {
            assert_eq!(
                definition
                    .as_object()
                    .unwrap()
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                ["description", "name", "random_state", "pipeline"]
            );
            assert_eq!(
                definition["pipeline"][0],
                original["definition"]["pipeline"][0]
            );
            assert_eq!(
                definition["pipeline"][0]["_comment"]
                    .as_object()
                    .unwrap()
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                ["z", "a"]
            );
            assert_eq!(
                definition["pipeline"][1]["branch"]
                    .as_object()
                    .unwrap()
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                ["z_msc", "a_snv"]
            );
            assert_eq!(
                definition["pipeline"][1],
                original["definition"]["pipeline"][1]
            );
            let terminal = &definition["pipeline"][3];
            assert_eq!(
                terminal
                    .as_object()
                    .unwrap()
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                ["name", "model", "_comment"]
            );
            assert_eq!(
                terminal["model"]
                    .as_object()
                    .unwrap()
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                ["params", "class"]
            );
            assert_eq!(
                terminal["model"]["params"]
                    .as_object()
                    .unwrap()
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                ["scale", "n_components"]
            );
            assert_eq!(terminal["model"]["params"]["scale"], false);
            assert_eq!(terminal["model"]["params"]["n_components"], index + 1);
        }
        // Plan/run admission keeps its current explicit generator refusal.
        let error = crate::portable_execution::plan(&original).unwrap_err();
        assert!(error.contains("$.pipeline[3]"), "{error}");
        let rejected = directory.path().join("rejected.json");
        let mut rejected_args = args.clone();
        rejected_args[4] = rejected.clone().into_os_string();
        for (field, value, expected) in [
            ("dataset", json!({"X":[[1]],"y":[1]}), "dataset"),
            ("dataset", Value::Null, "dataset"),
            (
                "profile",
                json!("portable_linear_regression.v1"),
                "unknown field",
            ),
            ("source_id", json!("spectra"), "unknown field"),
            (
                "schema_version",
                json!(2),
                "unsupported portable expansion request schema",
            ),
        ] {
            let mut invalid = original.clone();
            invalid[field] = value;
            std::fs::write(&input, serde_json::to_vec(&invalid).unwrap()).unwrap();
            let error = execute_archive_command(rejected_args.clone())
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{error}");
            assert!(!rejected.exists());
        }
        let mut unknown_root = original.clone();
        unknown_root["definition"]["unexpected"] = json!(true);
        std::fs::write(&input, serde_json::to_vec(&unknown_root).unwrap()).unwrap();
        let error = execute_archive_command(rejected_args)
            .unwrap_err()
            .to_string();
        assert!(error.contains("$.unexpected"), "{error}");
        assert!(!rejected.exists());
        assert!(options(
            ["portable-pipeline-expand", "--methods-library", "missing"]
                .into_iter()
                .map(OsString::from)
        )
        .is_err());
    }

    #[test]
    fn training_destinations_refuse_collisions_before_any_fit() {
        let directory = tempfile::tempdir().unwrap();
        let archive = directory.path().join("model.n4a");
        let mut args = BTreeMap::from([("archive".into(), archive.clone().into_os_string())]);
        args.insert(
            "output".into(),
            directory.path().join("./model.n4a").into_os_string(),
        );
        assert!(training_destinations(&args).is_err());
        args.remove("output");
        args.insert("results-directory".into(), archive.clone().into_os_string());
        assert!(training_destinations(&args).is_err());
        args.insert(
            "results-directory".into(),
            directory.path().join("missing/results").into_os_string(),
        );
        assert!(training_destinations(&args).is_err());
        args.remove("results-directory");
        std::fs::write(&archive, b"existing").unwrap();
        assert!(training_destinations(&args).is_err());
        assert_eq!(std::fs::read(&archive).unwrap(), b"existing");
    }

    #[test]
    #[cfg(unix)]
    fn raced_results_publication_rolls_back_only_own_archive() {
        let directory = tempfile::tempdir().unwrap();
        let archive = directory.path().join("model.n4a");
        let results = directory.path().join("results");
        let args = BTreeMap::from([
            ("archive".into(), archive.clone().into_os_string()),
            ("results-directory".into(), results.clone().into_os_string()),
        ]);
        let destinations = training_destinations(&args).unwrap();
        let stage = directory.path().join("stage.n4a");
        std::fs::write(&stage, b"complete archive").unwrap();
        let stage_results = directory.path().join("stage-results");
        std::fs::create_dir(&stage_results).unwrap();
        std::fs::write(stage_results.join("experiment.json"), b"verified").unwrap();
        // Another invocation reserves its target after our preflight.
        std::fs::create_dir(&results).unwrap();
        std::fs::write(results.join("owned-by-other"), b"preserve").unwrap();
        assert!(
            PublishedTrainingOutputs::publish(&stage, Some(&stage_results), &destinations).is_err()
        );
        assert!(!archive.exists());
        assert_eq!(
            std::fs::read(results.join("owned-by-other")).unwrap(),
            b"preserve"
        );
        assert!(stage_results.join("experiment.json").exists());
    }

    #[test]
    #[cfg(unix)]
    fn failed_emit_preserves_foreign_insertions_and_replacements_after_publication() {
        for change in [
            "insert",
            "replace-member",
            "replace-directory",
            "replace-archive",
        ] {
            let directory = tempfile::tempdir().unwrap();
            let archive = directory.path().join("model.n4a");
            let results = directory.path().join("results");
            let output = directory.path().join("output.json");
            let args = BTreeMap::from([
                ("archive".into(), archive.clone().into_os_string()),
                ("results-directory".into(), results.clone().into_os_string()),
                ("output".into(), output.clone().into_os_string()),
            ]);
            let destinations = training_destinations(&args).unwrap();
            let stage = directory.path().join("stage.n4a");
            let stage_results = directory.path().join("stage-results");
            std::fs::write(&stage, b"complete archive").unwrap();
            std::fs::create_dir(&stage_results).unwrap();
            std::fs::write(stage_results.join("manifest.json"), b"verified").unwrap();
            std::fs::create_dir(stage_results.join("nested")).unwrap();
            std::fs::write(stage_results.join("nested/owned"), b"owned bytes").unwrap();
            let published =
                PublishedTrainingOutputs::publish(&stage, Some(&stage_results), &destinations)
                    .unwrap();
            match change {
                "insert" => std::fs::write(results.join("foreign"), b"preserve").unwrap(),
                "replace-member" => {
                    std::fs::rename(
                        results.join("manifest.json"),
                        directory.path().join("original-manifest"),
                    )
                    .unwrap();
                    // Identical bytes defeat a content/size-only ownership test.
                    std::fs::write(results.join("manifest.json"), b"verified").unwrap();
                }
                "replace-directory" => {
                    std::fs::rename(&results, directory.path().join("original-results")).unwrap();
                    // Even a replacement empty directory belongs to its writer.
                    std::fs::create_dir(&results).unwrap();
                }
                "replace-archive" => {
                    std::fs::rename(&archive, directory.path().join("original-archive")).unwrap();
                    std::fs::write(&archive, b"complete archive").unwrap();
                }
                _ => unreachable!(),
            }
            // Inject a failure after publication, exactly at the final emit.
            std::fs::write(&output, b"foreign output").unwrap();
            assert!(emit_json(&args, &json!({"published": true})).is_err());
            drop(published);
            assert_eq!(std::fs::read(&output).unwrap(), b"foreign output");
            if change == "replace-archive" {
                assert_eq!(std::fs::read(&archive).unwrap(), b"complete archive");
                assert!(!results.exists());
            } else {
                assert!(!archive.exists());
                match change {
                    "insert" => {
                        assert_eq!(std::fs::read(results.join("foreign")).unwrap(), b"preserve");
                        assert!(!results.join("manifest.json").exists());
                        assert!(!results.join("nested").exists());
                    }
                    "replace-member" => {
                        assert_eq!(
                            std::fs::read(results.join("manifest.json")).unwrap(),
                            b"verified"
                        );
                        assert!(!results.join("nested").exists());
                    }
                    "replace-directory" => {
                        assert!(results.is_dir());
                        assert!(directory
                            .path()
                            .join("original-results/manifest.json")
                            .exists());
                    }
                    _ => unreachable!(),
                }
            }
            eprintln!("post-publication emit failure preserves foreign {change}");
        }
    }

    #[test]
    #[cfg(not(unix))]
    fn failed_emit_conservatively_preserves_published_paths_without_strong_identity() {
        let directory = tempfile::tempdir().unwrap();
        let archive = directory.path().join("model.n4a");
        let stage = directory.path().join("stage.n4a");
        std::fs::write(&stage, b"complete archive").unwrap();
        let published = PublishedTrainingOutputs::publish(
            &stage,
            None,
            &TrainingDestinations {
                archive: archive.clone(),
                results: None,
            },
        )
        .unwrap();
        drop(published);
        assert_eq!(std::fs::read(archive).unwrap(), b"complete archive");
    }

    #[test]
    fn strict_transport_options_do_not_accept_fit_or_arbitrary_passthrough() {
        for args in [
            vec!["replay-process", "--phase", "REFIT"],
            vec!["replay-methods", "--adapter", "borrowed-controller"],
            vec!["replay-methods", "--phase", "FIT_CV"],
            vec!["inspect", "--archive", "a", "--archive", "b"],
            vec!["read-member", "--output"],
            vec!["train"],
        ] {
            assert!(options(args.into_iter().map(OsString::from)).is_err());
        }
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
    fn procedure_results_content_types_are_the_dag_ml_declarations() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("types.json");
        let mut args = BTreeMap::new();
        args.insert("output".to_owned(), output.clone().into_os_string());
        execute("procedure-results-content-types", &args).unwrap();
        let types: Value = serde_json::from_slice(&std::fs::read(output).unwrap()).unwrap();
        let types = types.as_object().unwrap();
        assert_eq!(
            types.len(),
            dag_ml_core::PROCEDURE_RESULTS_CONTENT_TYPES.len()
        );
        for declaration in dag_ml_core::PROCEDURE_RESULTS_CONTENT_TYPES {
            assert_eq!(types[declaration.member]["id"], declaration.id);
            assert_eq!(types[declaration.member]["version"], declaration.version);
        }
        assert!(options(
            ["procedure-results-content-types", "--input", "x"]
                .into_iter()
                .map(OsString::from)
        )
        .is_err());
    }

    #[test]
    fn archive_identity_requires_exact_lowercase_raw_sha() {
        let sha = "a".repeat(64);
        let view = json!({"archive_sha256": sha});
        assert!(ensure_archive_identity(&view, &OsString::from("a".repeat(64))).is_ok());
        for value in ["A".repeat(64), "b".repeat(64), "a".repeat(63)] {
            assert!(ensure_archive_identity(&view, &OsString::from(value)).is_err());
        }
    }

    #[test]
    fn invalid_archive_is_refused_before_any_worker_or_output() {
        let directory = tempfile::tempdir().unwrap();
        let archive = directory.path().join("invalid.n4a");
        std::fs::write(&archive, b"not a Core archive").unwrap();
        let output = directory.path().join("must-not-exist.json");
        let mut args = BTreeMap::new();
        args.insert("archive".to_owned(), archive.into_os_string());
        args.insert("output".to_owned(), output.clone().into_os_string());
        args.insert("dag-cli".to_owned(), OsString::from("must-not-spawn"));
        assert!(execute("replay-process", &args).is_err());
        assert!(execute("replay-methods", &args).is_err());
        assert!(!output.exists());
    }

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn n4a_commands_use_strict_options_and_retrain_has_no_recipe() {
        for args in [
            vec!["n4a-retrain", "--recipe", "recipe.json"],
            vec!["n4a-retrain", "--source-id", "spectra"],
            vec!["n4a-predict", "--phase", "FIT_CV"],
            vec!["n4a-predict", "--adapter", "borrowed-controller"],
            vec!["n4a-produce", "--dag-cli", "dag"],
            vec!["n4a-inspect", "--methods-library", "libn4m.so"],
            vec!["n4a-inspect", "--archive", "a", "--archive", "b"],
        ] {
            assert!(options(args.into_iter().map(OsString::from)).is_err());
        }
        for command in ["n4a-inspect", "n4a-produce", "n4a-predict", "n4a-retrain"] {
            assert!(options([OsString::from(command)]).is_ok());
        }
        let source = |command| options([command, "--source-id", ""].map(OsString::from));
        assert!(source("pipeline-run").is_ok());
        assert!(source("workflow-run").is_err());
    }

    #[test]
    fn memory_budget_flag_is_optional_decimal_u64_on_every_n4a_command() {
        for command in [
            "n4a-inspect",
            "n4a-write",
            "n4a-read",
            "n4a-produce",
            "n4a-predict",
            "n4a-retrain",
        ] {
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
    fn refuses_a_model_of_1_10() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/parity/fixtures/model_1_10.n4a");
        let args = BTreeMap::from([("archive".to_owned(), path.into_os_string())]);
        let error = execute("model-file", &args).unwrap_err().to_string();
        assert!(
            error.contains("model_1_10.n4a")
                && error.contains("earlier version wrote it")
                && error.contains("train again")
                && error.contains("predict"),
            "{error}"
        );
    }

    #[test]
    fn n4a_inspect_refuses_a_non_container_without_output_or_legacy_loader() {
        let directory = tempfile::tempdir().unwrap();
        let archive = directory.path().join("invalid.n4a");
        std::fs::write(&archive, b"not a canonical container").unwrap();
        let output = directory.path().join("must-not-exist.json");
        let args = BTreeMap::from([
            ("archive".to_owned(), archive.into_os_string()),
            ("output".to_owned(), output.clone().into_os_string()),
        ]);
        assert!(execute("n4a-inspect", &args).is_err());
        assert!(!output.exists());
    }

    #[test]
    fn prediction_rows_are_aligned_once_by_physical_sample_id() {
        let physical = strings(&["c", "a", "b"]);
        // The owner replay keeps its own sorted order.
        let replay = strings(&["a", "b", "c"]);
        let rows = vec![vec![1.0, 10.0], vec![2.0, 20.0], vec![3.0, 30.0]];
        let aligned = align_rows_by_id(&physical, &replay, &rows).unwrap();
        assert_eq!(
            aligned,
            vec![vec![3.0, 30.0], vec![1.0, 10.0], vec![2.0, 20.0]]
        );
    }

    #[test]
    fn prediction_alignment_refuses_missing_extra_and_repeated_ids() {
        let rows = vec![vec![1.0], vec![2.0], vec![3.0]];
        let replay = strings(&["a", "b", "c"]);
        // Missing physical row, unknown physical ID, repeated physical ID.
        assert!(align_rows_by_id(&strings(&["a", "b"]), &replay, &rows).is_err());
        assert!(align_rows_by_id(&strings(&["a", "b", "x"]), &replay, &rows).is_err());
        assert!(align_rows_by_id(&strings(&["a", "a", "b"]), &replay, &rows).is_err());
        // Repeated replay ID and ragged ID/row counts.
        assert!(align_rows_by_id(&replay, &strings(&["a", "a", "c"]), &rows).is_err());
        assert!(align_rows_by_id(&replay, &replay, &rows[..2]).is_err());
    }

    #[test]
    fn aligned_prediction_preserves_names_units_and_requires_one_block() {
        let replay = json!({"outputs": [{
            "binding": {"target_names": ["protein", "moisture"], "target_units": ["g", null]},
            "predictions": [{
                "sample_ids": ["s-1", "s-2"], "target_names": ["protein", "moisture"],
                "values": [[1.0, 2.0], [3.0, 4.0]],
            }],
        }]});
        let (names, units, rows) = aligned_prediction(&replay, &strings(&["s-2", "s-1"])).unwrap();
        assert_eq!(names, strings(&["protein", "moisture"]));
        assert_eq!(units, json!(["g", null]));
        assert_eq!(rows, vec![vec![3.0, 4.0], vec![1.0, 2.0]]);
        let mut renamed = replay.clone();
        renamed["outputs"][0]["predictions"][0]["target_names"] = json!(["moisture", "protein"]);
        assert!(aligned_prediction(&renamed, &strings(&["s-2", "s-1"])).is_err());
        let mut two_blocks = replay.clone();
        let block = two_blocks["outputs"][0]["predictions"][0].clone();
        two_blocks["outputs"][0]["predictions"] = json!([block.clone(), block]);
        assert!(aligned_prediction(&two_blocks, &strings(&["s-2", "s-1"])).is_err());
        let mut narrow = replay;
        narrow["outputs"][0]["predictions"][0]["values"] = json!([[1.0], [3.0]]);
        assert!(aligned_prediction(&narrow, &strings(&["s-2", "s-1"])).is_err());
    }
}

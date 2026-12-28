//! Read a persisted experiment through dag-ml's validated native results store.
//!
//! Scores and predictions remain owned by the native results triple; a linked
//! Core Archive V2 is a separate model transport, not a checkpoint or workspace.

pub use crate::results_read::{read_results, ResultsReader};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

#[cfg(not(target_arch = "wasm32"))]
use dag_ml_results::read_native_results;
use dag_ml_results::{NativePredictionRow, NativeResultsView};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Index of a closed experiment. Its members have no copy of the result.
pub(crate) const SCHEMA: &str = "nirs4all.experiment.v2";
pub(crate) const RESULT_FILES: [&str; 3] =
    ["manifest.json", "score_set.json", "predictions.parquet"];

/// A closed, checked view of one persisted experiment.
pub struct ExperimentResults {
    pub path: PathBuf,
    pub index: Value,
    pub run_id: String,
    pub winner_variant_id: String,
    pub native: NativeResultsView,
    pub model_archive: Option<PathBuf>,
}

impl ExperimentResults {
    /// A workspace has already verified the members and selected the revision.
    pub fn from_workspace(path: PathBuf, run_id: String, view: &Value) -> Result<Self, String> {
        let native = crate::results_read::results_view(view)?;
        let winner_variant_id = required(&native.manifest, "selected_variant_id")?.to_owned();
        let index = serde_json::json!({"schema":SCHEMA,"run_id":run_id,
            "winner_variant_id":winner_variant_id,"model_archive":null});
        checked(&native, &run_id, &winner_variant_id)?;
        Ok(Self {
            path,
            index,
            run_id,
            winner_variant_id,
            native,
            model_archive: None,
        })
    }

    pub fn summary(&self) -> Value {
        serde_json::json!({
            "schema":SCHEMA, "run_id": self.run_id, "winner_variant_id":self.winner_variant_id,
            "variant_ids": variants(&self.native),
            "score_report_count":self.native.score_set["reports"].as_array().map_or(0,Vec::len),
            "prediction_row_count":self.native.predictions.len(),
            "selection_metric":self.native.score_set["selection_metric"],
            "model_archive":self.model_archive,
            "validation_level":if self.model_archive.is_some() {"native_results_and_model_prediction_closure"}else{"native_results"},
            "unattested_display_fields":["dataset","task_type"]
        })
    }

    /// The rows to export from a stored experiment.
    pub fn projection(
        &self,
        kind: &str,
        variant: Option<&str>,
        partition: Option<&str>,
        fold: Option<&str>,
        arrays: bool,
    ) -> Result<Vec<Value>, String> {
        match kind {
            "predictions" => self.rows(variant, partition, fold, arrays),
            "scores" if fold.is_some() => {
                Err("score export filters use variant_id and partition".into())
            }
            "scores" => self.scores(variant, partition),
            _ => Err("kind must be 'predictions' or 'scores'".into()),
        }
    }

    /// Show which of the stored reports describe the selected variant.
    pub fn scores(
        &self,
        variant: Option<&str>,
        partition: Option<&str>,
    ) -> Result<Vec<Value>, String> {
        Ok(self
            .compare(variant, partition)?
            .into_iter()
            .map(|report| {
                let mut shown = report.clone();
                shown["is_winner"] = Value::Bool(report["variant_id"] == self.winner_variant_id);
                shown
            })
            .collect())
    }

    /// Keep a projection without arrays as it was returned by the workspace.
    pub fn rows(
        &self,
        variant: Option<&str>,
        partition: Option<&str>,
        fold: Option<&str>,
        arrays: bool,
    ) -> Result<Vec<Value>, String> {
        self.predictions(variant, partition, fold)?
            .into_iter()
            .map(|row| {
                let mut value = serde_json::to_value(row).map_err(|e| e.to_string())?;
                if !arrays {
                    crate::results_read::drop_arrays(&mut value);
                }
                Ok(value)
            })
            .collect()
    }

    /// Native score reports in their stored partition/fold scope.
    pub fn compare(
        &self,
        variant_id: Option<&str>,
        partition: Option<&str>,
    ) -> Result<Vec<&Value>, String> {
        self.check_variant(variant_id)?;
        Ok(self.native.score_set["reports"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|report| {
                variant_id.is_none_or(|id| report["variant_id"].as_str() == Some(id))
                    && partition.is_none_or(|name| report["partition"].as_str() == Some(name))
            })
            .collect())
    }

    /// Native prediction rows, preserving physical sample IDs and target shape.
    pub fn predictions(
        &self,
        variant_id: Option<&str>,
        partition: Option<&str>,
        fold_id: Option<&str>,
    ) -> Result<Vec<&NativePredictionRow>, String> {
        self.check_variant(variant_id)?;
        Ok(self
            .native
            .predictions
            .iter()
            .filter(|row| {
                variant_id.is_none_or(|id| row.variant_id == id)
                    && partition.is_none_or(|name| row.partition == name)
                    && fold_id.is_none_or(|id| row.fold_id == id)
            })
            .collect())
    }

    fn check_variant(&self, variant_id: Option<&str>) -> Result<(), String> {
        if let Some(id) = variant_id.filter(|id| !variants(&self.native).contains(id)) {
            return Err(format!("unknown variant_id {id:?}"));
        }
        Ok(())
    }
}

fn variants(native: &NativeResultsView) -> BTreeSet<&str> {
    native
        .predictions
        .iter()
        .map(|row| row.variant_id.as_str())
        .chain(
            native.score_set["reports"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|row| row["variant_id"].as_str()),
        )
        .collect()
}

fn checked(native: &NativeResultsView, run: &str, winner: &str) -> Result<(), String> {
    if required(&native.manifest, "run_id")? != run
        || required(&native.manifest, "selected_variant_id")? != winner
    {
        return Err("native result identity disagrees with experiment".into());
    }
    if !variants(native).contains(winner) {
        return Err("winner is absent from native results".into());
    }
    Ok(())
}

fn invalid(message: impl Into<String>) -> String {
    message.into()
}

pub(crate) fn regular_file(path: &Path) -> Result<(), String> {
    let metadata =
        fs::symlink_metadata(path).map_err(|error| format!("{}: {error}", path.display()))?;
    if !metadata.file_type().is_file() {
        return Err(invalid(format!(
            "experiment member is not a regular file: {}",
            path.display()
        )));
    }
    Ok(())
}

fn sha256(path: &Path) -> Result<String, String> {
    regular_file(path)?;
    let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

fn required<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    value[key]
        .as_str()
        .ok_or_else(|| invalid(format!("experiment {key} must be a string")))
}

/// Whether the scores of an experiment hold those of its model. A run with `top_k` also has
/// the scores of its other final models.
fn holds_scores(all: &Value, model: &Value) -> bool {
    let reports = |scores: &Value| scores["reports"].as_array().cloned().unwrap_or_default();
    let all_reports = reports(all);
    let mut rest = all.clone();
    rest["reports"] = model["reports"].clone();
    rest == *model
        && reports(model)
            .iter()
            .all(|report| all_reports.contains(report))
}

/// Reopen a Python/Core-created experiment and revalidate its native triple.
pub fn open_experiment_results(path: impl AsRef<Path>) -> Result<ExperimentResults, String> {
    let path = path.as_ref();
    let read = |file: PathBuf| {
        regular_file(&file)?;
        fs::read(file).map_err(|error| error.to_string())
    };
    let index = read(path.join("experiment.json"))?;
    let [manifest, scores, predictions] =
        RESULT_FILES.map(|name| read(path.join("results").join(name)));
    let file = path.join("model.n4a");
    let model = file
        .try_exists()
        .map_err(|error| error.to_string())?
        .then(|| read(file))
        .transpose()?;
    read_experiment(
        path,
        &index,
        &manifest?,
        &scores?,
        predictions?,
        model.as_deref(),
    )
}

/// Validate the same experiment from a folder or the bytes supplied by a page.
pub(crate) fn read_experiment(
    path: &Path,
    index: &[u8],
    manifest: &[u8],
    scores: &[u8],
    predictions: Vec<u8>,
    archive: Option<&[u8]>,
) -> Result<ExperimentResults, String> {
    let index: Value = serde_json::from_slice(index)
        .map_err(|error| format!("invalid experiment index: {error}"))?;
    let schema = required(&index, "schema")?;
    if schema != SCHEMA {
        return Err(format!("unsupported experiment schema: {schema}"));
    }
    let run_id = required(&index, "run_id")?.to_owned();
    let winner_variant_id = required(&index, "winner_variant_id")?.to_owned();
    if run_id.is_empty() || winner_variant_id.is_empty() {
        return Err(invalid("experiment run and winner IDs must be nonempty"));
    }
    let declared = index["results"]
        .as_object()
        .ok_or_else(|| invalid("invalid results inventory"))?;
    if declared.keys().map(String::as_str).collect::<BTreeSet<_>>()
        != RESULT_FILES.into_iter().collect()
    {
        return Err(invalid("invalid results inventory"));
    }
    for (name, bytes) in RESULT_FILES
        .into_iter()
        .zip([manifest, scores, &predictions])
    {
        let actual = format!("{:x}", Sha256::digest(bytes));
        if declared[name].as_str() != Some(actual.as_str()) {
            return Err(invalid(format!("experiment result hash mismatch: {name}")));
        }
    }
    // The browser module has no Parquet compression, so an experiment holds none.
    let native = dag_ml_results::read_native_results_bytes(manifest, scores, predictions, false)
        .map_err(|error| error.to_string())?;
    checked(&native, &run_id, &winner_variant_id)?;
    if index.get("model_archive").is_none() {
        return Err("missing experiment model_archive".into());
    }
    let model_archive = if index["model_archive"].is_null() {
        if archive.is_some() {
            return Err(invalid("experiment has an undeclared model.n4a"));
        }
        None
    } else {
        let model = &index["model_archive"];
        if required(model, "path")? != "model.n4a" || model.as_object().unwrap().len() != 2 {
            return Err(invalid("invalid model archive path"));
        }
        let model_path = path.join("model.n4a");
        let bytes = archive.ok_or("experiment is missing model.n4a")?;
        let model_hash = format!("{:x}", Sha256::digest(bytes));
        if Some(model_hash.as_str()) != model["sha256"].as_str() {
            return Err(invalid("experiment model archive hash mismatch"));
        }
        let archive = crate::n4a_native_package::load_native_package_bytes(
            bytes,
            None,
            crate::n4a::N4aMemoryBudget::host_allocator(),
        )
        .map_err(|error| error.to_string())?;
        let package = archive
            .predictor_package()
            .map_err(|error| error.to_string())?;
        let outcome = archive
            .training_outcome()
            .map_err(|error| error.to_string())?;
        if outcome.run_id.as_str() != run_id
            || outcome.selected_variant_id.as_str() != winner_variant_id
            || native.manifest["training_outcome_fingerprint"].as_str()
                != Some(outcome.outcome_fingerprint.as_str())
            || !holds_scores(
                &native.score_set,
                &serde_json::to_value(&outcome.score_set).map_err(|error| error.to_string())?,
            )
            || package.training_outcome.outcome_fingerprint != outcome.outcome_fingerprint
            || package
                .execution_bundle
                .selected_variant_id
                .as_ref()
                .map(|id| id.as_str())
                != Some(winner_variant_id.as_str())
        {
            return Err(invalid(
                "model archive does not close over experiment winner",
            ));
        }
        // The rows of a recipe run name their reports in the score set, which is the one of
        // the outcome: `read_native_results_bytes` compares them.
        if native.manifest.get("run").is_none() {
            let rows: Vec<Value> = native
                .predictions
                .iter()
                .map(|row| serde_json::to_value(row).map_err(|error| error.to_string()))
                .collect::<Result<_, _>>()?;
            crate::result_projection::validate_training_predictions(outcome, &rows)?;
        }
        Some(model_path)
    };
    Ok(ExperimentResults {
        index,
        path: path.to_path_buf(),
        run_id,
        winner_variant_id,
        native,
        model_archive,
    })
}

#[cfg(not(target_arch = "wasm32"))]
/// Persist the exact native training evidence without rescoring or reselection.
///
/// CV score reports keep their fold scopes; prediction rows contain the native
/// retained OOF averages, CV ensembles and selected final output blocks. An
/// absent final target block stays absent rather than being reconstructed.
pub fn write_training_results(
    outcome: &dag_ml_core::TrainingOutcome,
    dataset: &crate::DatasetPackage,
    source_id: &str,
    directory: impl AsRef<Path>,
) -> Result<NativeResultsView, String> {
    outcome.validate().map_err(|error| error.to_string())?;
    let _ = source_id; // IO/source attestation already bound the signed outcome.
    let projected = crate::result_projection::project_training_predictions(
        outcome,
        &dataset.name,
        &dataset.task_type,
    )?;
    let rows: Vec<NativePredictionRow> = projected
        .into_iter()
        .map(|row| serde_json::from_value(row).map_err(|error| error.to_string()))
        .collect::<Result<_, _>>()?;
    let selected = outcome.selected_variant_id.as_str();
    let scores = serde_json::to_value(&outcome.score_set).map_err(|error| error.to_string())?;
    let manifest = serde_json::json!({
        "schema_version": 2, "engine": "dag-ml", "run_id": outcome.run_id.as_str(),
        "selected_variant_id": selected, "training_outcome_fingerprint": outcome.outcome_fingerprint,
        "score_set_hash": dag_ml_results::score_set_hash(&scores),
        "files": {"score_set": "score_set.json", "predictions": "predictions.parquet"}
    });
    fs::create_dir(directory.as_ref()).map_err(|error| error.to_string())?;
    dag_ml_results::write_native_results(directory.as_ref(), manifest, scores, rows)
        .map_err(|error| error.to_string())?;
    read_native_results(directory).map_err(|error| error.to_string())
}

/// Write an archive, in a new folder when its own is missing. It takes the place of an older
/// file at once, or not at all.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn publish_archive(archive: &crate::n4a::OwnedN4a, path: &Path) -> Result<(), String> {
    let parent = path.parent().filter(|path| !path.as_os_str().is_empty());
    let parent = parent.unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
    let mut file = tempfile::NamedTempFile::new_in(parent).map_err(|error| error.to_string())?;
    std::io::Write::write_all(file.as_file_mut(), archive.archive_bytes())
        .and_then(|()| file.as_file_mut().sync_all())
        .map_err(|error| error.to_string())?;
    file.persist(path)
        .map_err(|error| format!("{}: {}", path.display(), error.error))?;
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
/// Save the result of a recipe run and its model as an experiment, which a workspace
/// imports. It takes the place of an older experiment, and of nothing else.
pub fn save_run(
    record: &Value,
    destination: impl AsRef<Path>,
) -> Result<ExperimentResults, String> {
    let results = record.get("results").ok_or("the record has no results")?;
    let view = crate::results_read::results_view(results)?;
    let native = tempfile::tempdir().map_err(|error| error.to_string())?;
    let files = native.path();
    dag_ml_results::write_native_results(files, view.manifest, view.score_set, view.predictions)
        .map_err(|error| error.to_string())?;
    // A recipe with `refit: false` has scores and no model.
    let model = files.join("model.n4a");
    let has_model = !record["package"].is_null();
    if has_model {
        let budget = crate::n4a::N4aMemoryBudget::host_allocator();
        let archive = crate::n4a_owner_native::recipe_archive(record, budget);
        publish_archive(&archive.map_err(|error| error.to_string())?, &model)?;
    }
    let save =
        |target: &Path| save_experiment_results(files, target, has_model.then_some(&model), None);
    let target = destination.as_ref();
    if !target.join("experiment.json").is_file() {
        return save(target);
    }
    let text = |error: std::io::Error| error.to_string();
    let parent = target.parent().filter(|path| !path.as_os_str().is_empty());
    let aside = tempfile::tempdir_in(parent.unwrap_or(Path::new("."))).map_err(text)?;
    let older = aside.path().join("older");
    fs::rename(target, &older).map_err(text)?;
    let saved = save(target);
    if saved.is_err() {
        fs::rename(&older, target).map_err(text)?;
    }
    saved
}

/// Atomically save a native result and optional selected Core Archive V2.
/// Native run and winner identity are read from the result manifest.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_experiment_results(
    native_directory: impl AsRef<Path>,
    destination: impl AsRef<Path>,
    model_archive: Option<&Path>,
    expected: Option<(&str, &str)>,
) -> Result<ExperimentResults, String> {
    let source = native_directory.as_ref();
    let target = destination.as_ref();
    if fs::symlink_metadata(target).is_ok() {
        return Err("experiment destination already exists".into());
    }
    let parent = target
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    let temporary = tempfile::Builder::new()
        .prefix(".nirs4all-experiment-")
        .tempdir_in(parent)
        .map_err(|error| error.to_string())?;
    let result_directory = temporary.path().join("results");
    fs::create_dir(&result_directory).map_err(|error| error.to_string())?;
    let mut inventory = serde_json::Map::new();
    for name in RESULT_FILES {
        regular_file(&source.join(name))?;
        let member = result_directory.join(name);
        fs::copy(source.join(name), &member).map_err(|error| error.to_string())?;
        inventory.insert(name.into(), Value::String(sha256(&member)?));
    }
    let manifest: Value;
    let (run, winner) = if let Some(ids) = expected {
        ids
    } else {
        manifest = serde_json::from_slice(
            &fs::read(result_directory.join("manifest.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("invalid native manifest: {e}"))?;
        (
            required(&manifest, "run_id")?,
            required(&manifest, "selected_variant_id")?,
        )
    };
    let model = if let Some(archive) = model_archive {
        regular_file(archive)?;
        let member = temporary.path().join("model.n4a");
        fs::copy(archive, &member).map_err(|error| error.to_string())?;
        serde_json::json!({"path": "model.n4a", "sha256": sha256(&member)?})
    } else {
        Value::Null
    };
    let index = serde_json::json!({
        "schema": SCHEMA, "run_id": run,
        "winner_variant_id": winner,
        "results": inventory, "model_archive": model
    });
    fs::write(
        temporary.path().join("experiment.json"),
        serde_json::to_vec(&index).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    // Verify the copied files once. The publication renames the same files.
    let mut saved = open_experiment_results(temporary.path())?;
    crate::publish_directory_noreplace(temporary.path(), target)?;
    saved.path = target.to_path_buf();
    saved.model_archive = saved.model_archive.map(|_| target.join("model.n4a"));
    Ok(saved)
}

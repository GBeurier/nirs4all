//! Keep a DAG-ML result and optional inert host annotation in one immutable object.
//! A host may link the retained experiment it used (`source_run`). An
//! experiment import may also declare one supplemental prediction output for
//! unlabelled rows (`experiment_output`). Neither relation turns a
//! host-declared prediction into a training fold, a measurement or proof of
//! model execution.

use super::{digest, identifier, publish, read_object, Result};
use dag_ml_core::standalone_prediction::{
    StandaloneClassificationPredictionV1 as Classification, StandaloneIntervalV1,
    StandaloneRegressionPredictionV1 as Regression,
    STANDALONE_CLASSIFICATION_PREDICTION_PROFILE as CLASSIFICATION,
};
use dag_ml_core::TargetDomain;
use dag_ml_results::{NativeResultsView, ScorePurpose};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeSet;
use std::path::Path;

const REGRESSION: &str = "dag-ml.standalone-regression-prediction.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Append {
    prediction_id: String,
    profile: Option<String>,
    prediction: Value,
    bounds: Option<Vec<StandaloneIntervalV1>>,
    annotation: Option<Annotation>,
    input_dataset: Option<Value>,
    source_run: Option<SourceRun>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceRun {
    run_id: String,
    sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_binding_id: Option<String>,
}

/// Points for observations without targets, produced by the final (REFIT)
/// output of the experiment imported in the same request. The owner block
/// carries the only arrays: physical sample IDs, the target axis and points.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Unscored {
    prediction_id: String,
    producer_node: String,
    producer_port: Option<String>,
    profile: Option<String>,
    prediction: Value,
    target_domain: Option<TargetDomain>,
}

/// Same-run relation, distinct from an external `source_run`. Core derives
/// every field from the verified experiment it publishes with the prediction.
/// It is a host declaration: no score, truth or replay attests the points.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExperimentOutput {
    run_id: String,
    sha256: String,
    producer_node: String,
    producer_port: Option<String>,
    variant_id: String,
}

impl ExperimentOutput {
    /// Bind the output to the primary measured final row of the selected
    /// variant, and keep the declared rows outside every measured identity.
    /// Without a score of the refit on its training rows, the fold rows of the
    /// same variant stand in for that row. With a single split they name only
    /// some of the training samples, and the overlap check covers only the
    /// samples that a stored row names.
    fn admit(
        &self,
        native: &NativeResultsView,
        evidence: &Evidence,
        domain: Option<&TargetDomain>,
    ) -> Result<()> {
        use dag_ml_core::metrics::ScoreSet;
        use dag_ml_core::policy::PredictionLevel;
        use dag_ml_core::PredictionPartition::{Final, Test, Train, Validation};
        let (labels, names, vocabulary) = match evidence {
            Evidence::Regression(result) => {
                let block = result.prediction();
                if block.calibration.is_some() || domain.is_some() {
                    return Err("unscored_prediction_points_only".into());
                }
                (
                    block.sample_labels.as_deref(),
                    block.target_names.as_deref(),
                    None,
                )
            }
            Evidence::Classification(result) => {
                let block = result.prediction();
                if block.observed_class_ids.is_some() {
                    return Err("unscored_prediction_observations_forbidden".into());
                }
                (
                    block.sample_labels.as_deref(),
                    block.target_name.as_ref().map(std::slice::from_ref),
                    Some(&block.vocabulary),
                )
            }
        };
        let (Some(ids), Some(targets)) = (labels, names) else {
            return Err("unscored_prediction_identity_required".into());
        };
        if native.manifest.get("score_links").is_none() {
            return Err("unscored_prediction_requires_linked_results".into());
        }
        let mut refit = Vec::new();
        let mut folds = Vec::new();
        let mut measured = BTreeSet::new();
        let mut covered = BTreeSet::new();
        for row in &native.predictions {
            if let Some(sample_ids) = &row.sample_ids {
                measured.extend(sample_ids.iter().map(String::as_str));
            }
            let links = row
                .score_links
                .as_ref()
                .ok_or("unscored_prediction_requires_linked_results")?;
            let primary = match row.partition.as_str() {
                "train" => links.train.as_ref(),
                "val" => links.val.as_ref(),
                "test" => links.test.as_ref(),
                _ => None,
            }
            .ok_or("unscored_prediction_requires_linked_results")?;
            let report = &primary.report;
            // An output is the exact producer and port, across all variants.
            if report.producer_node.as_str() != self.producer_node
                || report.producer_port != self.producer_port
            {
                continue;
            }
            if primary.purpose != ScorePurpose::Measurement {
                continue;
            }
            if !row.arrays_present || row.sample_ids.as_ref().is_none_or(Vec::is_empty) {
                return Err("unscored_prediction_measurement_ids_required".into());
            }
            covered.insert(report);
            if row.variant_id != self.variant_id
                || report
                    .variant_id
                    .as_ref()
                    .is_none_or(|id| id.as_str() != self.variant_id)
            {
                continue;
            }
            match (row.partition.as_str(), &report.partition) {
                ("train", Final) | ("test", Test)
                    if row.fold_id == "final" && report.fold_id.is_none() =>
                {
                    refit.push((row, report));
                }
                ("val", Validation) => folds.push((row, report)),
                _ => {}
            }
        }
        let scores = ScoreSet::deserialize(&native.score_set)?;
        // The selected training population is needed even when a final test
        // row exists. A test row alone says nothing about the fitted samples.
        if !refit.iter().any(|(row, _)| row.partition == "train") {
            // A run without a refit has no final output. Another model of
            // the variant can have the reports of the refit.
            let mut variant_was_refit = false;
            let mut output_was_scored = false;
            for report in &scores.reports {
                if report.fold_id.is_none()
                    && matches!(report.partition, Final | Test)
                    && report
                        .variant_id
                        .as_ref()
                        .is_some_and(|id| id.as_str() == self.variant_id)
                {
                    variant_was_refit = true;
                    output_was_scored |= report.partition == Final
                        && report.producer_node.as_str() == self.producer_node
                        && report.producer_port == self.producer_port;
                }
            }
            if !variant_was_refit || output_was_scored || folds.is_empty() {
                return Err("unscored_prediction_producer_mismatch".into());
            }
            if refit.is_empty() {
                refit = folds;
            }
        }
        // The owner results reader validates every projected link. A caller
        // can still omit a projection entirely. Require the array projection
        // of each direct sample measurement on this output across variants.
        // Train-pool reports and score-only summaries are not direct rows.
        if scores.reports.iter().any(|report| {
            report.producer_node.as_str() == self.producer_node
                && report.producer_port == self.producer_port
                && report.level == PredictionLevel::Sample
                && report.prediction_id.is_some()
                && report.row_count != 0
                && matches!(report.partition, Train | Validation | Test | Final)
                && !covered.contains(&report.key())
        }) {
            return Err("unscored_prediction_measurement_ids_required".into());
        }
        let task = if vocabulary.is_some() {
            "classification"
        } else {
            "regression"
        };
        for (row, key) in refit {
            if row.task_type != task
                || row.target_names.as_slice() != targets
                || usize::try_from(row.target_width).ok() != Some(targets.len())
            {
                return Err("unscored_prediction_target_mismatch".into());
            }
            if let Some(vocabulary) = vocabulary {
                // Discrete codes from two independently fitted binning recipes
                // can coincide. Match the exact REFIT scope, including fit IDs.
                let report = scores
                    .reports
                    .iter()
                    .find(|report| report.key() == *key)
                    .ok_or("unscored_prediction_producer_mismatch")?;
                // Without a measured refit there are only folds. Each fold fits
                // its own bins from the same recipe.
                let fitted = report.target_domain.as_ref();
                let same_domain = if key.partition == Validation {
                    fitted.map(|fold| &fold.recipe_fingerprint)
                        == domain.map(|refit| &refit.recipe_fingerprint)
                } else {
                    fitted == domain
                };
                if !same_domain {
                    return Err("unscored_prediction_domain_mismatch".into());
                }
                let fixed = native.classification_vocabulary(row)?;
                let aligned = if let Some(domain) = domain {
                    fixed.is_none()
                        && domain.class_labels.len() == vocabulary.class_labels.len()
                        && domain
                            .class_labels
                            .iter()
                            .zip(&vocabulary.label_names)
                            .enumerate()
                            .all(|(id, (label, name))| {
                                *label == id as f64 && name.as_u64() == Some(id as u64)
                            })
                } else {
                    fixed.as_ref() == Some(vocabulary)
                };
                if !aligned {
                    return Err("unscored_prediction_vocabulary_mismatch".into());
                }
            }
        }
        if ids.iter().any(|id| measured.contains(id.as_str())) {
            return Err("unscored_prediction_sample_overlap".into());
        }
        Ok(())
    }
}

impl Unscored {
    /// Validate the complete link before publishing any experiment object.
    pub(super) fn admit(
        self,
        verified: &crate::results::ExperimentResults,
        sha256: &str,
    ) -> Result<Stored<Evidence>> {
        identifier(&self.prediction_id)?;
        let result = Evidence::admit(self.profile.as_deref(), self.prediction, None)?;
        let output = ExperimentOutput {
            run_id: verified.run_id.clone(),
            sha256: sha256.to_owned(),
            producer_node: self.producer_node,
            producer_port: self.producer_port,
            variant_id: verified.winner_variant_id.clone(),
        };
        output.admit(&verified.native, &result, self.target_domain.as_ref())?;
        Ok(Stored {
            prediction_id: self.prediction_id,
            result,
            target_domain: self.target_domain,
            annotation: None,
            input_dataset: None,
            source_run: None,
            experiment_output: Some(output),
        })
    }
}

/// A published prediction object and its catalog summary. Only `insert`
/// writes SQL, inside the caller's publication transaction.
pub(super) struct Staged {
    prediction_id: String,
    entry: Value,
    source_run: Option<SourceRun>,
    experiment_output: Option<ExperimentOutput>,
}

impl Staged {
    pub(super) fn insert(
        self,
        tx: &rusqlite::Transaction<'_>,
        next: i64,
        expected_workspace_id: Option<&str>,
        initial_experiment: bool,
    ) -> Result<(i64, Value)> {
        if let Some(source) = &self.source_run {
            // Check the retained variant in the write transaction. Later
            // removal of the run does not erase the prediction's provenance.
            if !tx
                .prepare("SELECT 1 FROM workspace WHERE id=?1")?
                .exists([expected_workspace_id])?
            {
                return Err("workspace_identity_mismatch".into());
            }
            let run = super::experiment::select_for_prediction(tx, &source.run_id)?;
            if !super::is_experiment(&run)?
                || run["model_retained"] != true
                || super::reference(&run)? != source.sha256
            {
                return Err("prediction_source_mismatch".into());
            }
            match (
                run["host_refit"]["outputs"].as_array(),
                source.output_binding_id.as_deref(),
            ) {
                (Some(outputs), Some(id))
                    if outputs
                        .iter()
                        .filter(|output| output["output_binding_id"].as_str() == Some(id))
                        .count()
                        == 1 => {}
                (None, None) => {}
                _ => return Err("prediction_source_mismatch".into()),
            }
        }
        if let Some(output) = &self.experiment_output {
            let run = super::experiment::select_export(tx, &output.run_id, Some(&output.sha256))?;
            if !super::is_experiment(&run)?
                || super::reference(&run)? != output.sha256
                || run["winner_variant_id"] != output.variant_id.as_str()
            {
                return Err("prediction_experiment_mismatch".into());
            }
            // Existing IDs still go through insert_entry's exact identity
            // check, including the experiment digest, so retries are safe.
            if !initial_experiment
                && !tx
                    .prepare("SELECT 1 FROM entries WHERE id=?1")?
                    .exists([&self.prediction_id])?
            {
                return Err("unscored_prediction_requires_initial_import".into());
            }
        }
        let revision = super::insert_entry(
            tx,
            next,
            &self.prediction_id,
            "prediction",
            self.entry.clone(),
        )?;
        Ok((revision, self.entry))
    }
}

/// An annotation may supply host presentation or provenance. Nothing here
/// overrides the owner block or participates in interval reconstruction.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Annotation {
    profile: String,
    payload: Map<String, Value>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Stored<T> {
    prediction_id: String,
    result: T,
    #[serde(skip_serializing_if = "Option::is_none")]
    target_domain: Option<TargetDomain>,
    annotation: Option<Annotation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_dataset: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_run: Option<SourceRun>,
    // Absent from every other pathway, so their bytes and summaries are unchanged.
    #[serde(skip_serializing_if = "Option::is_none")]
    experiment_output: Option<ExperimentOutput>,
}

impl Stored<Evidence> {
    /// Publish the exact object bytes and derive the catalog summary from them.
    pub(super) fn stage(self, root: &Path) -> Result<Staged> {
        let bytes = serde_json::to_vec(&self)?;
        let hash = digest(&bytes);
        publish(root, &bytes, &hash)?;
        let entry = self.result.summary(
            &self.prediction_id,
            &hash,
            self.source_run.as_ref(),
            self.experiment_output.as_ref(),
        );
        Ok(Staged {
            prediction_id: self.prediction_id,
            entry,
            source_run: self.source_run,
            experiment_output: self.experiment_output,
        })
    }
}

// Keep the original regression bytes. Deserialization always dispatches by
// the declared catalog profile, never by trial decoding the other profile.
#[derive(Serialize)]
#[serde(untagged)]
pub(super) enum Evidence {
    Regression(Regression),
    Classification(Classification),
}

impl Evidence {
    fn admit(
        profile: Option<&str>,
        prediction: Value,
        bounds: Option<&[StandaloneIntervalV1]>,
    ) -> Result<Self> {
        match profile.unwrap_or(REGRESSION) {
            REGRESSION => Ok(Self::Regression(Regression::admit(
                serde_json::from_value(prediction)?,
                bounds,
            )?)),
            CLASSIFICATION => {
                if bounds.is_some() {
                    return Err("classification_bounds_unsupported".into());
                }
                Ok(Self::Classification(Classification::admit(
                    serde_json::from_value(prediction)?,
                )?))
            }
            _ => Err("unsupported_prediction_profile".into()),
        }
    }

    fn summary(
        &self,
        id: &str,
        hash: &str,
        source: Option<&SourceRun>,
        output: Option<&ExperimentOutput>,
    ) -> Value {
        let (profile, fingerprint, rows, targets, coverages) = match self {
            Self::Regression(result) => {
                let block = result.prediction();
                let coverages = block
                    .calibration
                    .iter()
                    .flat_map(|calibration| calibration.quantiles.iter().map(|q| q.coverage))
                    .collect::<Vec<_>>();
                (
                    REGRESSION,
                    result.result_fingerprint(),
                    block.points.len(),
                    block.points[0].len(),
                    coverages,
                )
            }
            Self::Classification(result) => (
                CLASSIFICATION,
                result.result_fingerprint(),
                result.prediction().predicted_class_ids.len(),
                1,
                Vec::new(),
            ),
        };
        let mut summary = json!({
            "prediction_id": id, "profile": profile, "result_fingerprint": fingerprint,
            "sha256": hash, "sample_count": rows, "target_count": targets,
            "coverages": coverages, "validation_level": "host_declared",
        });
        if let Some(source) = source {
            summary["source_run"] = json!(source);
        }
        if let Some(output) = output {
            summary["experiment_output"] = json!(output);
        }
        summary
    }

    fn input(&self, input: Option<Value>) -> Result<Option<Value>> {
        let Some(input) = input else { return Ok(None) };
        let dataset = nirs4all_io_core::public_dataset::normalize_dataset(&input)?;
        let ids = dataset["dataset"]["sample_ids"]
            .as_array()
            .ok_or("missing_input_sample_ids")?;
        let (count, labels) = match self {
            Self::Regression(result) => (
                result.prediction().points.len(),
                &result.prediction().sample_labels,
            ),
            Self::Classification(result) => (
                result.prediction().predicted_class_ids.len(),
                &result.prediction().sample_labels,
            ),
        };
        if ids.len() != count
            || labels.as_ref().is_some_and(|labels| {
                !ids.iter()
                    .zip(labels)
                    .all(|(id, label)| id.as_str() == Some(label.as_str()))
            })
        {
            return Err("prediction_input_identity_mismatch".into());
        }
        Ok(Some(dataset))
    }
}

impl Append {
    pub(super) fn insert(
        self,
        root: &Path,
        db: &mut rusqlite::Connection,
        expected_workspace_id: Option<&str>,
        expected: Option<i64>,
    ) -> Result<(i64, Value)> {
        identifier(&self.prediction_id)?;
        if self.source_run.is_some() && (expected_workspace_id.is_none() || expected.is_none()) {
            return Err("prediction_source_pin_required".into());
        }
        if let Some(annotation) = &self.annotation {
            identifier(&annotation.profile)?;
        }
        let result = Evidence::admit(
            self.profile.as_deref(),
            self.prediction,
            self.bounds.as_deref(),
        )?;
        // An external append can never declare a same-run experiment output.
        let staged = Stored {
            prediction_id: self.prediction_id,
            input_dataset: result.input(self.input_dataset)?,
            result,
            annotation: self.annotation,
            source_run: self.source_run,
            experiment_output: None,
            target_domain: None,
        }
        .stage(root)?;
        let (tx, next) = super::publication(db, root, expected)?;
        let published = staged.insert(&tx, next, expected_workspace_id, false)?;
        tx.commit()?;
        Ok(published)
    }
}

/// Copy references at one catalog revision, then verify the immutable objects
/// after releasing the SQL read lock. A filter may match no entries.
pub(super) fn entries(db: &rusqlite::Connection, id: Option<&str>) -> Result<Vec<(String, Value)>> {
    if let Some(id) = id {
        return Ok(super::lookup_optional(db, id, "prediction")?
            .map(|entry| (id.to_owned(), entry))
            .into_iter()
            .collect());
    }
    let mut statement =
        db.prepare("SELECT id,metadata FROM entries WHERE kind='prediction' ORDER BY revision")?;
    let mut rows = statement.query([])?;
    let mut references = Vec::new();
    while let Some(row) = rows.next()? {
        references.push((
            row.get(0)?,
            serde_json::from_str(&row.get::<_, String>(1)?)?,
        ));
    }
    Ok(references)
}

pub(super) fn read(root: &Path, id: &str, entry: &Value) -> Result<Value> {
    let bytes = read_object(root, entry)?;
    let stored: Stored<Value> = serde_json::from_slice(&bytes)?;
    let result = match entry["profile"].as_str() {
        Some(REGRESSION) => Evidence::Regression(serde_json::from_value(stored.result)?),
        Some(CLASSIFICATION) => Evidence::Classification(serde_json::from_value(stored.result)?),
        _ => return Err("unsupported_prediction_profile".into()),
    };
    if stored.prediction_id != id
        || &result.summary(
            id,
            super::reference(entry)?,
            stored.source_run.as_ref(),
            stored.experiment_output.as_ref(),
        ) != entry
    {
        return Err("prediction_identity_mismatch".into());
    }
    let mut value = json!({
        "prediction_id": id,
        "result_fingerprint": entry["result_fingerprint"],
        "annotation": stored.annotation,
    });
    if let Some(source) = stored.source_run {
        value["source_run"] = json!(source);
    }
    if let Some(output) = stored.experiment_output {
        value["experiment_output"] = json!(output);
    }
    if let Some(domain) = stored.target_domain {
        value["target_domain"] = json!(domain);
    }
    if let Some(dataset) = result.input(stored.input_dataset)? {
        value["input_dataset"] = dataset;
    }
    match result {
        Evidence::Regression(result) => {
            value["prediction"] = serde_json::to_value(result.prediction())?;
            value["intervals"] = serde_json::to_value(result.intervals())?;
        }
        Evidence::Classification(result) => {
            value["prediction"] = serde_json::to_value(result.prediction())?;
            value["intervals"] = Value::Null;
        }
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_workspace::{create, execute, SCHEMA};

    fn call(root: &Path, operation: &Value, options: Value) -> Result<Value> {
        let mut request = options;
        request["operation"] = operation.clone();
        request["schema"] = json!(SCHEMA);
        execute(root, &request.to_string(), None)
    }

    fn prediction() -> Result<Value> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../tests/parity/fixtures/standalone_prediction.json");
        let mut fixture: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        fixture["name"] = json!("append_prediction");
        for key in ["profile", "reference"] {
            fixture.as_object_mut().unwrap().remove(key);
        }
        Ok(fixture)
    }

    #[test]
    fn points_without_calibration_have_no_intervals() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let root = directory.path();
        create(root, "conformal", true)?;
        let points = json!({"schema_version":1,"target_names":null,"sample_labels":null,
                            "points":[[-2.0],[1.25]],"calibration":null});
        call(
            root,
            &json!({"name":"append_prediction","prediction_id":"points","prediction":points}),
            json!({}),
        )?;
        let stored = call(
            root,
            &json!({"name":"read_prediction","prediction_id":"points"}),
            json!({"read_only":true}),
        )?;
        let result = &stored["result"];
        assert_eq!(result["prediction"], points);
        assert_eq!(result["intervals"], json!([]));
        assert!(result["annotation"].is_null());
        Ok(())
    }

    #[test]
    fn a_radius_smaller_than_one_step_at_the_point_survives_storage() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let root = directory.path();
        create(root, "conformal", true)?;
        let mut request = prediction()?;
        request.as_object_mut().unwrap().remove("annotation");
        request["prediction_id"] = json!("tiny-radius");
        let point = &mut request["prediction"];
        point["target_names"] = json!(["zinc"]);
        point["sample_labels"] = json!(["Thé vert n° 12"]);
        point["points"] = json!([[1000.0]]);
        point["calibration"]["source"]["fingerprint"] = json!(digest(b"[[0],[5e-14],[6e-14]]"));
        point["calibration"]["quantiles"] = json!([{"coverage":0.5,"radii":[5e-14]}]);
        // Both 1000 +/- 5e-14 round to 1000 in binary64.
        request["bounds"] =
            json!([{"coverage":0.5,"bounds":{"lower":[[1000.0]],"upper":[[1000.0]]}}]);
        call(root, &request, json!({}))?;
        let stored = call(
            root,
            &json!({"name":"read_prediction","prediction_id":"tiny-radius"}),
            json!({"read_only":true}),
        )?;
        assert_eq!(stored["result"]["prediction"], request["prediction"]);
        assert_eq!(stored["result"]["intervals"], request["bounds"]);
        Ok(())
    }

    #[test]
    fn prediction_retries_keep_the_revision_and_ignore_materialized_bounds() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let root = directory.path();
        create(root, "conformal", true)?;
        let mut request = prediction()?;
        let list = || call(root, &json!({"name":"list"}), json!({"read_only":true}));
        assert_eq!(
            call(root, &request, json!({"expected_revision":0}))?["revision"],
            1
        );
        let before = list()?;
        assert_eq!(
            call(root, &request, json!({"expected_revision":1}))?["revision"],
            1
        );
        let mut plain = request.clone();
        plain.as_object_mut().unwrap().remove("bounds");
        assert_eq!(call(root, &plain, json!({}))?["revision"], 1);
        let stale = call(root, &request, json!({"expected_revision":0})).unwrap_err();
        assert!(stale.to_string().contains("revision_conflict"));
        let mut changed = request.clone();
        changed["annotation"] = json!({"profile":"fixture.v1","payload":{"dataset":"other"}});
        assert!(call(root, &changed, json!({}))
            .unwrap_err()
            .to_string()
            .contains("identity_conflict"));
        request["prediction_id"] = json!("batch.2");
        assert!(call(root, &request, json!({"read_only":true}))
            .unwrap_err()
            .to_string()
            .contains("read_only"));
        assert_eq!(list()?, before);
        Ok(())
    }

    #[test]
    fn bulk_reads_follow_publication_order_and_verify_only_selected_objects() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let root = directory.path();
        create(root, "conformal", true)?;
        let read = |id: Option<&str>, revision: Option<u64>| {
            let mut op = json!({"name":"read_predictions"});
            if let Some(id) = id {
                op["prediction_id"] = json!(id);
            }
            let mut options = json!({"read_only":true});
            if let Some(n) = revision {
                options["expected_revision"] = json!(n);
            }
            call(root, &op, options)
        };
        assert_eq!(read(None, None)?["result"], json!([]));
        let mut request = prediction()?;
        request["prediction_id"] = json!("z");
        call(root, &request, json!({}))?;
        request["prediction_id"] = json!("a");
        let receipt = call(root, &request, json!({}))?;
        let batch = read(None, Some(2))?;
        assert_eq!(batch["revision"], 2);
        let rows = batch["result"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        for (row, id) in rows.iter().zip(["z", "a"]) {
            assert_eq!(row["prediction_id"], id);
            assert_eq!(read(Some(id), None)?["result"], json!([row]));
        }
        assert_eq!(read(Some("missing"), None)?["result"], json!([]));
        assert!(read(None, Some(1))
            .unwrap_err()
            .to_string()
            .contains("revision_conflict"));
        let object = root
            .join("objects")
            .join(receipt["result"]["sha256"].as_str().unwrap());
        std::fs::write(object, b"damaged")?;
        assert_eq!(read(Some("z"), None)?["result"], json!([rows[0]]));
        assert!(read(None, None)
            .unwrap_err()
            .to_string()
            .contains("object_integrity"));
        Ok(())
    }
}

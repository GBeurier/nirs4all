//! Keep a DAG-ML result and optional inert host annotation in one immutable object.
//! An independent prediction never implies a training run, fold or selected model.

use super::{digest, identifier, publish, read_object, Result};
use dag_ml_core::standalone_prediction::{
    StandaloneClassificationPredictionV1 as Classification, StandaloneIntervalV1,
    StandaloneRegressionPredictionV1 as Regression,
    STANDALONE_CLASSIFICATION_PREDICTION_PROFILE as CLASSIFICATION,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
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
struct Stored<T> {
    prediction_id: String,
    result: T,
    annotation: Option<Annotation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_dataset: Option<Value>,
}

// Keep the original regression bytes. Deserialization always dispatches by
// the declared catalog profile, never by trial decoding the other profile.
#[derive(Serialize)]
#[serde(untagged)]
enum Evidence {
    Regression(Regression),
    Classification(Classification),
}

impl Evidence {
    fn summary(&self, id: &str, hash: &str) -> Value {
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
        json!({
            "prediction_id": id, "profile": profile, "result_fingerprint": fingerprint,
            "sha256": hash, "sample_count": rows, "target_count": targets,
            "coverages": coverages, "validation_level": "host_declared",
        })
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
    pub(super) fn stage(self, root: &Path) -> Result<(String, Value)> {
        identifier(&self.prediction_id)?;
        if let Some(annotation) = &self.annotation {
            identifier(&annotation.profile)?;
        }
        let result = match self.profile.as_deref().unwrap_or(REGRESSION) {
            REGRESSION => Evidence::Regression(Regression::admit(
                serde_json::from_value(self.prediction)?,
                self.bounds.as_deref(),
            )?),
            CLASSIFICATION => {
                if self.bounds.is_some() {
                    return Err("classification_bounds_unsupported".into());
                }
                Evidence::Classification(Classification::admit(serde_json::from_value(
                    self.prediction,
                )?)?)
            }
            _ => return Err("unsupported_prediction_profile".into()),
        };
        let stored = Stored {
            prediction_id: self.prediction_id,
            input_dataset: result.input(self.input_dataset)?,
            result,
            annotation: self.annotation,
        };
        let bytes = serde_json::to_vec(&stored)?;
        let hash = digest(&bytes);
        publish(root, &bytes, &hash)?;
        let entry = stored.result.summary(&stored.prediction_id, &hash);
        Ok((stored.prediction_id, entry))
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
    if stored.prediction_id != id || &result.summary(id, super::reference(entry)?) != entry {
        return Err("prediction_identity_mismatch".into());
    }
    let mut value = json!({
        "prediction_id": id,
        "result_fingerprint": entry["result_fingerprint"],
        "annotation": stored.annotation,
    });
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

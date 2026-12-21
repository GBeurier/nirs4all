//! Keep a DAG-ML result and optional inert host annotation in one immutable object.
//! An independent prediction never implies a training run, fold or selected model.

use super::{digest, identifier, publish, read_object, Result};
use dag_ml_core::standalone_prediction::{
    StandaloneIntervalV1, StandaloneRegressionPredictionBlockV1,
    StandaloneRegressionPredictionV1 as Prediction,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::path::Path;

const PROFILE: &str = "dag-ml.standalone-regression-prediction.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Append {
    prediction_id: String,
    prediction: StandaloneRegressionPredictionBlockV1,
    bounds: Option<Vec<StandaloneIntervalV1>>,
    annotation: Option<Annotation>,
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
struct Stored {
    prediction_id: String,
    result: Prediction,
    annotation: Option<Annotation>,
}

impl Append {
    pub(super) fn stage(self, root: &Path) -> Result<(String, Value)> {
        identifier(&self.prediction_id)?;
        if let Some(annotation) = &self.annotation {
            identifier(&annotation.profile)?;
        }
        let stored = Stored {
            prediction_id: self.prediction_id,
            result: Prediction::admit(self.prediction, self.bounds.as_deref())?,
            annotation: self.annotation,
        };
        let bytes = serde_json::to_vec(&stored)?;
        let hash = digest(&bytes);
        publish(root, &bytes, &hash)?;
        let entry = summary(&stored.prediction_id, &stored.result, &hash);
        Ok((stored.prediction_id, entry))
    }
}

fn summary(id: &str, result: &Prediction, hash: &str) -> Value {
    let block = result.prediction();
    json!({
        "prediction_id": id,
        "profile": PROFILE,
        "result_fingerprint": result.result_fingerprint(),
        "sha256": hash,
        "sample_count": block.points.len(),
        "target_count": block.points[0].len(),
        "coverages": block.calibration.iter().flat_map(|calibration| {
            calibration.quantiles.iter().map(|q| q.coverage)
        }).collect::<Vec<_>>(),
        "validation_level": "host_declared",
    })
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
    if entry["profile"] != PROFILE {
        return Err("unsupported_prediction_profile".into());
    }
    let bytes = read_object(root, entry)?;
    let stored: Stored = serde_json::from_slice(&bytes)?;
    let result = stored.result;
    if stored.prediction_id != id || &summary(id, &result, super::reference(entry)?) != entry {
        return Err("prediction_identity_mismatch".into());
    }
    Ok(json!({
        "prediction_id": id,
        "prediction": result.prediction(),
        "result_fingerprint": result.result_fingerprint(),
        "intervals": result.intervals(),
        "annotation": stored.annotation,
    }))
}

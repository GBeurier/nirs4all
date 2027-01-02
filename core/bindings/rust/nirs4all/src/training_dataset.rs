//! Which dataset trained a model. A run keeps the identity of the dataset that the user gave, before
//! the recipe changes any row, so the model file answers too. It also keeps the names that nobody
//! gave to its rows: they say nothing outside this dataset.
use std::collections::{BTreeMap, BTreeSet, HashSet};

use dag_ml_core::ExecutionPlan;
use nirs4all_io_core::dataset::{CheckedDataset, Parent, CONTENT_PROFILE};
use serde_json::{json, Map, Value};

use crate::conformal_rows::numbers_text;
use crate::trained::Trained;

pub(crate) const IDENTITY: &str = "dataset_content";
/// The dataset of the rows that nobody named, see [`CheckedDataset::parent`].
pub(crate) const PARENT: &str = "dataset_rows";
/// The names of the rows that nobody gave.
pub(crate) const NUMBERED: &str = "numbered_rows";
/// Nobody named the targets: their names are `y` or the numbers of their columns.
pub(crate) const UNNAMED_TARGETS: &str = "unnamed_targets";

/// The samples of the rows that have a sample and no name of their own, as the scans of a leaf.
const ROW_SAMPLES: &str = "row_samples";

/// The entry of a run for the dataset that the user gave. The dataset computes its identity once.
pub(super) fn identity(dataset: &CheckedDataset) -> (String, Value) {
    let digest = dataset.identity();
    let digest = digest.iter().map(|byte| format!("{byte:02x}"));
    let identity = json!({
        "profile": CONTENT_PROFILE, "algorithm": "sha256", "fingerprint": digest.collect::<String>(),
    });
    (IDENTITY.into(), identity)
}

/// The fingerprint that [`identity`] wrote in the metadata of a campaign.
pub(super) fn written(metadata: &BTreeMap<String, Value>) -> Option<String> {
    Some(metadata.get(IDENTITY)?["fingerprint"].as_str()?.to_owned())
}

/// The fingerprint of the rows that a run read: two runs with the same one compare.
pub(super) fn fingerprint(outcome: &dag_ml_core::TrainingOutcome) -> Result<String, String> {
    if let Some(known) = written(&outcome.effective_plan.campaign.metadata) {
        return Ok(known);
    }
    dag_ml_core::stable_json_fingerprint(&outcome.data_identities).map_err(|e| e.to_string())
}

/// The entry of a run that tells the numbers of its rows from those of another dataset.
pub(super) fn parent(rows: &Parent) -> (String, Value) {
    (PARENT.into(), numbers_text(rows).into())
}

/// The names of these rows.
pub(super) fn names<'a>(data: &'a CheckedDataset, rows: &[u32]) -> Vec<&'a str> {
    let names = rows.iter().map(|row| &data.rows.names[*row as usize]);
    names.map(|name| name.as_str()).collect()
}

/// The entry of a run that names the samples of its `unnamed` rows, when the dataset names some.
pub(super) fn row_samples(data: &CheckedDataset, unnamed: &[u32]) -> Option<(String, Value)> {
    let names = names(data, unnamed);
    let known = names.iter().copied().collect::<HashSet<_>>();
    let samples = unnamed.iter().map(|row| data.rows.origin(*row as usize));
    let named = names.iter().zip(samples);
    let named = named.filter(|(_, sample)| !known.contains(sample));
    let named = named.map(|(name, sample)| ((*name).to_owned(), json!(sample)));
    let named = named.collect::<Map<_, _>>();
    (!named.is_empty()).then(|| (ROW_SAMPLES.into(), Value::Object(named)))
}

/// Whether the model trained on `dataset`: the same samples, with their names, values, targets and
/// partitions.
pub fn trained_on(model: &Trained, dataset: &CheckedDataset) -> Result<bool, String> {
    let campaign = &model.package()?.effective_plan.campaign;
    let (key, given) = identity(dataset);
    Ok(campaign.metadata.get(&key) == Some(&given))
}

/// The dataset of the rows without names in the plan of a training.
pub(crate) fn parent_of_plan(plan: &ExecutionPlan) -> Option<&Value> {
    plan.campaign.metadata.get(PARENT)
}

/// See [`row_samples`].
pub(crate) fn samples_of_plan(plan: &ExecutionPlan) -> BTreeMap<String, String> {
    let samples = plan.campaign.metadata.get(ROW_SAMPLES);
    let samples = samples.and_then(|samples| serde_json::from_value(samples.clone()).ok());
    samples.unwrap_or_default()
}

/// The names of the rows of a training that nobody gave.
pub(crate) fn unnamed_of_plan(plan: &ExecutionPlan) -> Option<BTreeSet<String>> {
    let names = plan.campaign.metadata.get(NUMBERED)?;
    serde_json::from_value(names.clone()).ok()
}

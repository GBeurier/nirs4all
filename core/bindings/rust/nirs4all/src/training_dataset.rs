//! Which dataset trained a model. A run keeps the content identity that IO gives to the
//! dataset of the user, before the recipe changes any row, so the model file answers too. It
//! also keeps the names that nobody gave to its rows: they say nothing outside this dataset.
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::ExecutionPlan;
use nirs4all_io_core::public_dataset as io;
use serde_json::Value;

pub(crate) const IDENTITY: &str = "dataset_content";
/// The dataset of the rows that nobody named, see [`io::row_parent`].
pub(crate) const PARENT: &str = "dataset_rows";

/// The samples of the rows that have a sample and no name of their own, as the scans of a leaf.
const ROW_SAMPLES: &str = "row_samples";

/// The entry of a run for the dataset that the user gave. `known` is its identity, when IO
/// wrote it already.
pub(super) fn identity(dataset: &Value, known: Option<&Value>) -> Option<(String, Value)> {
    let known = known.filter(|known| known.is_object()).cloned();
    let identity = known.or_else(|| io::labelled_dataset_content_identity(dataset).ok());
    identity.map(|identity| (IDENTITY.into(), identity))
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
pub(super) fn parent(rows: &Value) -> (String, Value) {
    (PARENT.into(), rows["dataset"].clone())
}

/// The entry of a run that names the samples of its `unnamed` rows, when the dataset names some.
pub(super) fn row_samples(record: &Value, unnamed: &BTreeSet<String>) -> Option<(String, Value)> {
    let list = |names: &Value| names.as_array().cloned().unwrap_or_default();
    let rows = list(&record["dataset"]["sample_ids"]).into_iter();
    let rows = rows.zip(list(&record["origin_ids"]));
    let rows = rows.filter_map(|(id, sample)| Some((id.as_str()?.to_owned(), sample)));
    let named = |sample: &Value| sample.as_str().is_some_and(|name| !unnamed.contains(name));
    let rows = rows.filter(|(id, sample)| unnamed.contains(id) && named(sample));
    let rows = rows.collect::<serde_json::Map<_, _>>();
    (!rows.is_empty()).then(|| (ROW_SAMPLES.into(), Value::Object(rows)))
}

/// The fingerprint of the dataset in the record of a run. The file of a model has none.
pub(crate) fn of_record(model: &Value) -> Option<&str> {
    model["package"]["effective_plan"]["campaign"]["metadata"][IDENTITY]["fingerprint"].as_str()
}

/// Whether the model of a run trained on `dataset`: the same samples, with their names, values,
/// targets and partitions.
pub fn trained_on(model: &Value, dataset: &Value) -> Result<bool, String> {
    is_dataset(of_record(model), dataset)
}

/// Whether `dataset` has the fingerprint `known`, which a file can leave out.
pub(crate) fn is_dataset(known: Option<&str>, dataset: &Value) -> Result<bool, String> {
    let given = io::labelled_dataset_content_identity(dataset)?;
    let known = known.ok_or("the file of this model does not say which dataset trained it. Ask the result of its run, or export the model again with the part `identity` in `contents`: a digest of the whole dataset, with which who has all its values but one can find this one")?;
    Ok(given["fingerprint"] == known)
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

/// The names of the rows of a training that nobody gave, see [`io::unnamed_rows`].
pub(crate) fn unnamed_of_plan(plan: &ExecutionPlan) -> Option<BTreeSet<String>> {
    let names = plan.campaign.metadata.get(io::NUMBERED)?;
    serde_json::from_value(names.clone()).ok()
}

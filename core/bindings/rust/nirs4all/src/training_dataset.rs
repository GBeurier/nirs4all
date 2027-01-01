//! Which dataset trained a model. A run keeps the content identity that IO gives to the
//! dataset of the user, before the recipe changes any row, so the model file answers too. It
//! also keeps the names that nobody gave to its rows: they say nothing outside this dataset.
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::ExecutionPlan;
use nirs4all_io_core::public_dataset as io;
use serde_json::Value;

const IDENTITY: &str = "dataset_content";
/// The dataset of the rows that nobody named, see [`io::row_parent`].
const PARENT: &str = "dataset_rows";

/// The samples of the rows that have a sample and no name of their own, as the scans of a leaf.
const ROW_SAMPLES: &str = "row_samples";

/// The entry of a run for the dataset that the user gave. `known` is its identity, when IO
/// wrote it already.
pub(super) fn identity(dataset: &Value, known: Option<&Value>) -> Option<(String, Value)> {
    let known = known.filter(|known| known.is_object()).cloned();
    let identity = known.or_else(|| io::labelled_dataset_content_identity(dataset).ok());
    identity.map(|identity| (IDENTITY.into(), identity))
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

/// Whether the run in `model` trained on `dataset`: the same samples, with their names,
/// values, targets and partitions.
pub fn trained_on(request: &Value) -> Result<bool, String> {
    let model = &request["model"];
    let campaign = &model["training_outcome"]["effective_plan"]["campaign"];
    if !campaign.is_object() {
        return Err("`model` is the record of a run".into());
    }
    let given = io::labelled_dataset_content_identity(&request["dataset"])?;
    Ok(campaign["metadata"][IDENTITY] == given)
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

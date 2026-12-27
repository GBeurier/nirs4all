//! Which dataset trained a model. A run keeps the content identity that IO gives to the
//! dataset of the user, before the recipe changes any row, so the model file answers too. It
//! also keeps the names that nobody gave to its rows: they say nothing outside this dataset.
use std::collections::BTreeSet;

use dag_ml_core::ExecutionPlan;
use nirs4all_io_core::public_dataset as io;
use serde_json::Value;

use crate::conformal_rows::RowIdentity;

const IDENTITY: &str = "dataset_content";
/// The dataset of the rows that nobody named, see [`io::row_parent`].
const PARENT: &str = "dataset_rows";

/// The entry of a run for the dataset that the user gave. `known` is its identity, when IO
/// wrote it already.
pub(super) fn identity(dataset: &Value, known: Option<&Value>) -> Option<(String, Value)> {
    let known = known.filter(|known| known.is_object()).cloned();
    let identity = known.or_else(|| io::labelled_dataset_content_identity(dataset).ok());
    identity.map(|identity| (IDENTITY.into(), identity))
}

/// The entry of a run that tells the numbers of its rows from those of another dataset. `dataset`
/// is the one that the user gave.
pub(super) fn parent(dataset: &Value) -> Option<(String, Value)> {
    RowIdentity::dataset_of(dataset).map(|identity| (PARENT.into(), identity))
}

/// Whether the run in `model` trained on `dataset`: the same samples, with their names,
/// values, targets and partitions. A model of an earlier version does not know, and says no.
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

/// The names of the rows of a training that nobody gave, see [`io::unnamed_rows`]. A model of
/// release 1.10 does not say which ones they are.
pub(crate) fn unnamed_of_plan(plan: &ExecutionPlan) -> Option<BTreeSet<String>> {
    let names = plan.campaign.metadata.get(io::NUMBERED)?;
    serde_json::from_value(names.clone()).ok()
}

/// The same for the record of a run.
pub(crate) fn parent_of(model: &Value) -> Option<&Value> {
    model["training_outcome"]["effective_plan"]["campaign"]["metadata"].get(PARENT)
}

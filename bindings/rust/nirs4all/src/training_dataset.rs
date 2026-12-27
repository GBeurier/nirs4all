//! Which dataset trained a model. A run keeps the content identity that IO gives to the
//! dataset of the user, before the recipe changes any row, so the model file answers too.
use dag_ml_core::{ExecutionPlan, PortablePredictorPackage};
use nirs4all_io_core::public_dataset as io;
use serde_json::Value;

const IDENTITY: &str = "dataset_content";

/// The entry of a run for the dataset that the user gave. `known` is its identity, when IO
/// wrote it already.
pub(super) fn identity(dataset: &Value, known: Option<&Value>) -> Option<(String, Value)> {
    let known = known.filter(|known| known.is_object()).cloned();
    let identity = known.or_else(|| io::labelled_dataset_content_identity(dataset).ok());
    identity.map(|identity| (IDENTITY.into(), identity))
}

/// Whether the run in `model` trained on `dataset`: the same samples, with their names,
/// values, targets and partitions. A model of an earlier version does not know, and says no.
pub fn trained_on(request: &Value) -> Result<bool, String> {
    let model = &request["model"];
    if !model["training_outcome"]["effective_plan"]["campaign"].is_object() {
        return Err("`model` is the record of a run".into());
    }
    let given = io::labelled_dataset_content_identity(&request["dataset"])?;
    Ok(content_of(model) == Some(&given))
}

/// The same for the package of a model.
pub(crate) fn content_of_package(package: &PortablePredictorPackage) -> Option<&Value> {
    content_of_plan(&package.effective_plan)
}

/// The same for the plan of a training.
pub(crate) fn content_of_plan(plan: &ExecutionPlan) -> Option<&Value> {
    plan.campaign.metadata.get(IDENTITY)
}

/// The content identity of the dataset that trained a model, when it has one.
pub(crate) fn content_of(model: &Value) -> Option<&Value> {
    model["training_outcome"]["effective_plan"]["campaign"]["metadata"].get(IDENTITY)
}

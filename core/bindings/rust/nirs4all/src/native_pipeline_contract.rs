//! Pure product recipe/envelope contracts, reusable in CPU and WASM bindings.
use dag_ml_core::{PortablePredictorPackage, TrainingOutcome};
use serde_json::Value;

use crate::run_states::RUN_RECORD_VERSION;

#[path = "dsl_pipeline_contract.rs"]
pub(crate) mod dsl;

/// Envelope of a pipeline trained from a DAG-ML DSL recipe.
pub const DSL_PIPELINE_SCHEMA: &str = "nirs4all.native-pipeline.v2";

/// Validate the product envelope and its signed upstream package/outcome closure.
pub fn validate_pipeline(record: &Value) -> Result<PortablePredictorPackage, String> {
    validate_run(record).map(|(_, package)| package)
}

/// [`validate_pipeline`], with the outcome of the training.
pub(crate) fn validate_run(
    record: &Value,
) -> Result<(TrainingOutcome, PortablePredictorPackage), String> {
    validate_envelope(record)?;
    let (outcome, package) = crate::run_states::trained(record)?;
    validate_parts(record, &outcome, &package)?;
    Ok((outcome, package))
}

pub(crate) fn validate_envelope(record: &Value) -> Result<(), String> {
    if record
        .get(crate::pipeline_workflow::dsl_unscored::ARCHIVE)
        .is_some()
    {
        return Err("a run with `prediction_names` has no score: it predicts, and `export` writes its model as a `.n4a` file for the other functions".into());
    }
    let keys = [
        "schema",
        "schema_version",
        "config",
        "training_outcome",
        "package",
        "states",
    ];
    if record.as_object().is_none_or(|o| {
        let more = ["results", "other_refits", "charts"];
        let more = more.iter().filter(|key| o.contains_key(**key));
        o.len() != keys.len() + more.count() || keys.iter().any(|k| !o.contains_key(*k))
    }) || record["schema"] != DSL_PIPELINE_SCHEMA
        || record["schema_version"] != RUN_RECORD_VERSION
    {
        return Err("this model was written by another version of nirs4all: train it again".into());
    }
    if record["package"].is_null() {
        let failure =
            &record["training_outcome"]["diagnostics"][dag_ml_core::cv_refit::REFIT_FAILURE];
        if let Some(failure) = failure.as_str() {
            return Err(format!(
                "this run has no fitted model: its refit on all the training rows failed: \
                 {failure}. Its cross-validation is kept"
            ));
        }
        return Err(
            "this run has no fitted model: its recipe has `refit: false`. Run the recipe with \
             `refit: true` to predict with it or to save it"
                .into(),
        );
    }
    let others = record["other_refits"].as_array().into_iter().flatten();
    // A pipeline whose refit failed has its cross-validation only.
    for other in others.filter(|other| !other["package"].is_null()) {
        validate_pipeline(other)?;
    }
    Ok(())
}

/// The rules of a record whose outcome and package DAG-ML has read.
pub(crate) fn validate_parts(
    record: &Value,
    outcome: &TrainingOutcome,
    package: &PortablePredictorPackage,
) -> Result<(), String> {
    crate::methods_contracts::validate_methods_bundle_controls(&outcome.execution_bundle)
        .map_err(|e| e.to_string())?;
    if package.training_outcome != outcome.validated_reference().map_err(|e| e.to_string())?
        || package.execution_bundle != outcome.execution_bundle
        || package.effective_plan != outcome.effective_plan
    {
        return Err("pipeline package differs from its native training outcome".into());
    }
    dsl::validate(&record["config"], package)
}

/// A model as a file gives it back.
#[cfg(test)]
pub(crate) fn read_pipeline(text: &str) -> Result<Value, String> {
    let record: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    validate_pipeline(&record)?;
    Ok(record)
}

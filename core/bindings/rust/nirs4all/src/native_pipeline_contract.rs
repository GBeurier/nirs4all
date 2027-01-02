//! Pure product recipe/envelope contracts, reusable in CPU and WASM bindings.
use dag_ml_core::PortablePredictorPackage;
use serde_json::Value;

use crate::run_states::RUN_RECORD_VERSION;

#[path = "dsl_pipeline_contract.rs"]
pub(crate) mod dsl;

/// Envelope of a pipeline trained from a DAG-ML DSL recipe.
pub const DSL_PIPELINE_SCHEMA: &str = "nirs4all.native-pipeline.v2";

/// The fitted model of a record, whose package must be a valid one for its recipe.
pub fn validate_pipeline(record: &Value) -> Result<PortablePredictorPackage, String> {
    validate_envelope(record)?;
    let package = crate::run_states::package(record)?;
    validate_package(&record["config"], &package)?;
    Ok(package)
}

fn validate_envelope(record: &Value) -> Result<(), String> {
    if record
        .get(crate::pipeline_workflow::dsl_unscored::ARCHIVE)
        .is_some()
    {
        return Err("a run with `prediction_names` has no score: it predicts, and `export` writes its model as a `.n4a` file for the other functions".into());
    }
    let keys = ["schema", "schema_version", "config", "package", "states"];
    if record.as_object().is_none_or(|o| {
        // The model of a file has no outcome: it would name the samples of the training.
        let more = ["training_outcome", "other_refits", "charts"];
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

/// The rules of a package that DAG-ML has read, for the recipe in `config`.
pub(crate) fn validate_package(
    config: &Value,
    package: &PortablePredictorPackage,
) -> Result<(), String> {
    crate::methods_contracts::validate_methods_bundle_controls(&package.execution_bundle)
        .map_err(|e| e.to_string())?;
    dsl::validate(config, package)
}

/// A model as a file gives it back.
#[cfg(test)]
pub(crate) fn read_pipeline(text: &str) -> Result<Value, String> {
    let record: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    validate_pipeline(&record)?;
    Ok(record)
}

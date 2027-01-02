//! What the package of a trained recipe must be, for the native and the browser bindings.
use dag_ml_core::PortablePredictorPackage;
use serde_json::Value;

#[path = "dsl_pipeline_contract.rs"]
pub(crate) mod dsl;

/// The rules of a package that DAG-ML has read, for the recipe in `config`.
pub(crate) fn validate_package(
    config: &Value,
    package: &PortablePredictorPackage,
) -> Result<(), String> {
    crate::methods_contracts::validate_methods_bundle_controls(&package.execution_bundle)
        .map_err(|e| e.to_string())?;
    dsl::validate(config, package)
}

/// A model as its file gives it back.
#[cfg(test)]
pub(crate) fn read_pipeline(
    model: &crate::trained::Trained,
) -> Result<crate::trained::Trained, String> {
    use crate::n4a_owner_native::{recipe_archive, recipe_record};
    let budget = crate::n4a::N4aMemoryBudget::host_allocator();
    let file = recipe_archive(model, budget).map_err(|error| error.to_string())?;
    recipe_record(&file).map_err(|error| error.to_string())
}

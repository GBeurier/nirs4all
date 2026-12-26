//! Each independent unit of the dataset counts once: the n rows of a unit weigh 1/n in every
//! fit, and a score compares one prediction for each unit. DAG-ML weighs and scores. This
//! module reads the units and gives the weights to the steps that learn.
use super::*;
use crate::methods_contracts::{N4mManifestMethod, NativePipelineStep};
use dag_ml_core::{ControllerCapability, NodeKind, SampleRelationSet, INDEPENDENT_UNIT_KEY};
use serde_json::json;

/// Whether an independent unit has several of these rows.
fn repeats(relations: &SampleRelationSet) -> bool {
    let units = relations.records.iter();
    let units = units.filter_map(|row| row.metadata.get(INDEPENDENT_UNIT_KEY));
    let mut seen = std::collections::BTreeSet::new();
    let mut units = units.filter_map(Value::as_str);
    units.any(|unit| !seen.insert(unit))
}

/// Whether a unit has several training rows, so that the fits need weights.
pub(super) fn weigh_fits(provider: &DatasetPackageMethodsProvider) -> bool {
    repeats(provider.relations())
}

/// Give the weights of the units to a step that learns from the training rows.
pub(super) fn weigh_step(
    method: &N4mManifestMethod,
    step: &mut NativePipelineStep,
) -> Result<(), String> {
    let id = &method.method_id;
    if step.role == "splitter" || !method.learns_rows() {
        return Ok(());
    }
    if !method.uses("sample_weight") {
        return Err(format!(
            "`{id}` learns from every row and takes no sample weights, and `independent_unit_ids` \
             gives several rows to one unit, which must count once. Choose one: a method that takes \
             weights, such as `n4m:models.regularized.weighted_pls`; one row for each unit, made \
             before the run as the mean of its rows; `aggregate`, which learns from every row and \
             adds the scores by unit; or the units in `groups` instead of `independent_unit_ids`, \
             which only keeps their rows together in the folds"
        ));
    }
    let weights = json!({"influence": true});
    let given = step
        .fit_inputs
        .insert("sample_weight".into(), weights.clone());
    if given.is_some_and(|given| given != weights) {
        return Err(format!(
            "`{id}` has a `sample_weight`, and the independent units of the dataset give the weights \
             of its fit: remove `sample_weight`, or `independent_unit_ids`"
        ));
    }
    Ok(())
}

/// Give the weights of the units to a list of steps. The stored recipe names them.
pub(super) fn weigh_recipe(
    library: &Path,
    provider: &DatasetPackageMethodsProvider,
    steps: &mut [NativePipelineStep],
) -> Result<(), String> {
    if !weigh_fits(provider) {
        return Ok(());
    }
    let _runtime =
        crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    let json = n4m::roles::manifest_json().map_err(|e| e.to_string())?;
    let manifest = crate::methods::N4mManifest::from_json(&json).map_err(|e| e.to_string())?;
    for step in steps {
        let mut methods = manifest.methods.iter();
        if let Some(method) = methods.find(|method| method.method_id == step.method_id) {
            weigh_step(method, step)?;
        }
    }
    Ok(())
}

/// Ask DAG-ML to count each unit once, when a unit has several training or test rows.
pub(super) fn count_once(
    request: &mut TrainingRequest,
    provider: &DatasetPackageMethodsProvider,
) -> Result<(), String> {
    if !provider.run_relations().into_iter().any(repeats) {
        return Ok(());
    }
    for manifest in &mut request.controller_manifests {
        // `weigh_step` admitted each step. When only test units have several rows, every
        // training row weighs 1, as in any fit.
        if manifest.operator_kind != NodeKind::Split {
            let weights = ControllerCapability::SupportsSampleWeights;
            manifest.capabilities.insert(weights);
        }
    }
    let names = request.options.outputs.iter();
    let names = names.flat_map(|output| output.target_names.clone());
    let targets = provider.training_targets(&names.collect::<Vec<_>>())?;
    let counted = request.count_units_once(provider.relations(), &targets);
    counted.map_err(|error| error.to_string())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "dsl_units_tests.rs"]
mod tests;

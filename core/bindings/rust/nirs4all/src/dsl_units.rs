//! Each independent unit of the dataset counts once: the n rows of a unit weigh 1/n in every
//! fit, and a score compares one prediction for each unit. DAG-ML weighs and scores. This
//! module reads the units and gives the weights to the steps that learn. A method without weights
//! learns when every unit has the same number of rows.
use super::*;
use crate::ask::ScanMethod;
use crate::methods_contracts::{MethodStep, N4mManifestMethod};
use crate::n4a_owner_portable::io_package_provider::RunProvider;
use dag_ml_core::{
    ControllerCapability, NodeKind, SampleRelationSet, TrainingTask, INDEPENDENT_UNIT_KEY,
};
use nirs4all_io_core::dataset::CheckedDataset;
use serde_json::json;

/// Whether an independent unit has several of these rows.
fn repeats(relations: &SampleRelationSet) -> bool {
    let units = relations.records.iter();
    let units = units.filter_map(|row| row.metadata.get(INDEPENDENT_UNIT_KEY));
    let mut seen = std::collections::HashSet::new();
    let mut units = units.filter_map(Value::as_str);
    units.any(|unit| !seen.insert(unit))
}

/// Whether a unit has several training rows, so that the fits need weights.
pub(super) fn weigh_fits(provider: &RunProvider) -> bool {
    repeats(provider.relations())
}

/// Give the weights of the units to a step that learns from the training rows.
pub(super) fn weigh_step(method: &N4mManifestMethod, step: &mut MethodStep) -> Result<(), String> {
    let id = &method.method_id;
    if step.role == "splitter" || !method.learns_rows() {
        return Ok(());
    }
    // Its fit refuses the units that do not all have the same number of rows.
    if !method.uses("sample_weight") {
        return Ok(());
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

/// The rows of each unit, whose mean prediction or most frequent class has the scores of the results,
/// as in the choice of the model.
pub(super) fn units(
    data: &CheckedDataset,
    task: TrainingTask,
) -> Result<super::dsl_aggregation::Scans, String> {
    let method = match task {
        TrainingTask::Classification => ScanMethod::Vote,
        TrainingTask::Regression => ScanMethod::Mean,
    };
    super::dsl_aggregation::units(data, method)
}

/// Ask DAG-ML to count each unit once, when a unit has several training or test rows. False when
/// every row is a unit.
pub(super) fn count_once(
    request: &mut TrainingRequest,
    provider: &RunProvider,
) -> Result<bool, String> {
    if !provider.run_relations().into_iter().any(repeats) {
        return Ok(false);
    }
    for manifest in &mut request.controller_manifests {
        // A step without weights checks the units of its fit. When only test units have several
        // rows, every training row weighs 1, as in any fit.
        if manifest.operator_kind != NodeKind::Split {
            let weights = ControllerCapability::SupportsSampleWeights;
            manifest.capabilities.insert(weights);
        }
    }
    let names = request.options.outputs.iter();
    let names = names.flat_map(|output| output.target_names.clone());
    let targets = provider.training_targets(&names.collect::<Vec<_>>())?;
    let counted = request.count_units_once(provider.relations(), &targets);
    counted.map_err(|error| error.to_string())?;
    Ok(true)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "dsl_units_tests.rs"]
mod tests;

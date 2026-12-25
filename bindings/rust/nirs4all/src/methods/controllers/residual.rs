//! Residual models: DAG-ML gives their learner `residual_targets`, the observed
//! target minus the out-of-fold predictions of the base model, and adds the
//! weighted correction to the base. DAG-ML also joins the predictions of the models of
//! the branches, one for each group or their mean; all these ends share one declared
//! controller.
use std::collections::BTreeMap;

use dag_ml_core::runtime::{NodeResult, NumericMatrix, NumericView, RuntimeController};
use dag_ml_core::{
    ControllerCapability, ControllerFitScope, ControllerId, ControllerManifest, DagMlError,
    HostControllerSpec, ModelInputPortSpec, NodeKind, NodeTask, Result, RngPolicy,
};

use crate::methods::contracts::{n4m_controller_id, N4mRole};

/// DAG-ML joins the predictions itself: it holds no state and calls no operator.
pub(crate) const METHODS_RESIDUAL_FUSION_CONTROLLER: &str = "controller:n4m.residual_fusion";

/// The port where the learner of a residual model reads its features.
const ORIGINAL: &str = "x_original";

/// Let the native models of one role learn from the predictions of other models: residuals,
/// or the features of the final model of a stack. The other recipes keep their request.
pub(crate) fn admit_stacked_models(
    controllers: &mut [ControllerManifest],
    role: N4mRole,
) -> Result<()> {
    for manifest in controllers.iter_mut() {
        if Some(manifest.controller_id.as_str()) == n4m_controller_id(role) {
            let learns = ControllerCapability::ConsumesOofPredictions;
            manifest.capabilities.insert(learns);
            // Without a step before it, the learner reads the dataset at this port. The
            // final model of a stack takes the rows and their targets there.
            if let Some(mut inputs) = manifest.model_input_spec()? {
                let port = inputs.ports.iter().find(|port| port.name == "x");
                inputs
                    .ports
                    .extend(port.cloned().map(|port| ModelInputPortSpec {
                        name: ORIGINAL.into(),
                        optional: true,
                        ..port
                    }));
                manifest.data_requirements = Some(serde_json::to_value(inputs)?);
            }
        }
    }
    Ok(())
}

/// Let the native regressor learn residuals, and declare the fusion.
pub(crate) fn admit_residual_models(controllers: &mut Vec<ControllerManifest>) -> Result<()> {
    admit_stacked_models(controllers, N4mRole::Regressor)?;
    admit_prediction_join(controllers)
}

/// Declare the join of predictions, once.
pub(crate) fn admit_prediction_join(controllers: &mut Vec<ControllerManifest>) -> Result<()> {
    let mut declared = controllers.iter();
    if declared.any(|manifest| manifest.operator_kind == NodeKind::PredictionJoin) {
        return Ok(());
    }
    let mut fusion = HostControllerSpec::new(
        METHODS_RESIDUAL_FUSION_CONTROLLER,
        "1.0.0",
        NodeKind::PredictionJoin,
    );
    fusion.rng_policy = RngPolicy::ExternallyDeterministic;
    let mut fusion = fusion.derive()?;
    fusion.fit_scope = ControllerFitScope::Stateless;
    controllers.push(fusion);
    Ok(())
}

pub(super) struct ResidualFusion(ControllerId);

impl ResidualFusion {
    pub(super) fn new() -> Result<Self> {
        ControllerId::new(METHODS_RESIDUAL_FUSION_CONTROLLER).map(Self)
    }
}

impl RuntimeController for ResidualFusion {
    fn controller_id(&self) -> &ControllerId {
        &self.0
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let node = &task.node_plan.node_id;
        Err(DagMlError::RuntimeValidation(format!(
            "`{node}` joins predictions in a way that DAG-ML does not compute"
        )))
    }
}

/// The input of a node: the learner of a residual model also reads its base, so
/// DAG-ML names its features `x_original`.
pub(super) fn feature_port(task: &NodeTask) -> &'static str {
    let bindings = &task.node_plan.data_bindings;
    if bindings
        .iter()
        .any(|binding| binding.input_name == ORIGINAL)
        || task.input_handles.contains_key("data:x_original")
    {
        ORIGINAL
    } else {
        "x"
    }
}

/// The fit rows of a learner, with the residuals in place of the observed target.
/// `rows` are all the fit rows of the scope, in any order.
pub(super) fn residual_rows(task: &NodeTask, rows: &NumericView) -> Result<Option<NumericView>> {
    let Some(residual) = &task.residual_targets else {
        return Ok(None);
    };
    let samples = residual.sample_ids.iter().zip(&residual.values);
    let samples = samples.collect::<BTreeMap<_, _>>();
    let values = rows.sample_ids.iter().map(|id| samples.get(id).copied());
    let values = values
        .collect::<Option<Vec<_>>>()
        .filter(|values| {
            values.len() == samples.len() && residual.target_names == rows.target_names
        })
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "the residual targets of `{}` differ from its fit rows or targets",
                task.node_plan.node_id
            ))
        })?;
    let mut learned = rows.clone();
    learned.y = Some(NumericMatrix {
        rows: values.len(),
        cols: rows.target_names.len(),
        values: values.into_iter().flatten().copied().collect(),
    });
    learned.validate("residual targets", true)?;
    Ok(Some(learned))
}

/// A controller that ignored them would learn the observed target without an error.
pub(crate) fn refuse_residual_targets(task: &NodeTask) -> Result<()> {
    if task.residual_targets.is_none() {
        return Ok(());
    }
    Err(DagMlError::RuntimeValidation(format!(
        "`{}` learns the residuals of another model, and `{}` fits only the observed target",
        task.node_plan.node_id, task.node_plan.controller_id
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dag_ml_core::{data::InMemoryDataProvider, runtime::RuntimeControllerRegistry};
    use serde_json::json;

    fn task(controller: &str, kind: &str) -> NodeTask {
        serde_json::from_value(json!({
            "run_id": "run:residual", "phase": "FIT_CV", "variant_id": null, "fold_id": "fold0",
            "seed": null,
            "node_plan": {
                "node_id": "model:learner", "kind": kind, "controller_id": controller,
                "controller_version": "1", "supported_phases": ["FIT_CV"],
                "fit_scope": "fold_train", "rng_policy": "uses_core_seed",
                "artifact_policy": "serializable", "input_nodes": [], "output_nodes": [],
                "shape_plan": null, "params_fingerprint": "f"
            },
            "residual_targets": {
                "base_producer": "model:base", "sample_ids": ["a"], "values": [[0.5]],
                "target_names": ["y"]
            }
        }))
        .unwrap()
    }

    /// The dataset features would replace the predictions without a message.
    #[test]
    fn a_model_refuses_predictions_without_their_held_out_deliveries() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let library = std::env::var_os("NIRS4ALL_METHODS_LIB").unwrap();
        let runtime =
            crate::methods::configure_methods_runtime_for_source(library.as_ref()).unwrap();
        let mut registry = RuntimeControllerRegistry::new();
        crate::methods::register_methods(&mut registry, runtime).unwrap();
        let provider = InMemoryDataProvider::new(ControllerId::new("controller:provider").unwrap());
        let regressor = n4m_controller_id(N4mRole::Regressor).unwrap();
        let mut task = task(regressor, "model");
        task.residual_targets = None;
        let params = &mut task.node_plan.params;
        params.insert("method_id".into(), json!("models.regularized.ridge"));
        let input = serde_json::from_value(json!({
            "producer_node": "model:base", "source_port": "oof", "target_port": "x_meta",
            "partition": "validation", "fold_id": "fold0", "sample_ids": ["a"],
            "values": [[0.5]], "prediction_width": 1
        }));
        task.prediction_inputs
            .insert("model:base.oof".into(), input.unwrap());
        let controller = registry.get(&ControllerId::new(regressor).unwrap());
        let refused = controller
            .unwrap()
            .invoke_with_data_provider(&task, &provider);
        let error = refused.unwrap_err().to_string();
        assert!(
            error.contains("has no separate held-out predictions"),
            "{error}"
        );
    }

    #[test]
    fn a_controller_that_fits_the_observed_target_refuses_residual_targets() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let library = std::env::var_os("NIRS4ALL_METHODS_LIB").unwrap();
        let runtime =
            crate::methods::configure_methods_runtime_for_source(library.as_ref()).unwrap();
        let mut registry = RuntimeControllerRegistry::new();
        crate::methods::register_methods(&mut registry, runtime).unwrap();
        let provider = InMemoryDataProvider::new(ControllerId::new("controller:provider").unwrap());
        let models = [
            crate::methods::METHODS_PLS_CONTROLLER_ID,
            crate::methods::METHODS_RIDGE_CONTROLLER_ID,
            crate::methods::METHODS_NATIVE_REGRESSION_CONTROLLER,
            "controller:n4m.classifier",
        ];
        for id in models {
            let controller = registry.get(&ControllerId::new(id).unwrap()).expect(id);
            let error = controller
                .invoke_with_data_provider(&task(id, "model"), &provider)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("fits only the observed target"),
                "{id}: {error}"
            );
        }
    }
}

//! Learners of a residual model: DAG-ML gives them `residual_targets`, the
//! observed target minus the out-of-fold predictions of the base model.
use dag_ml_core::{DagMlError, NodeTask, Result};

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
    use dag_ml_core::{
        data::InMemoryDataProvider, runtime::RuntimeControllerRegistry, ControllerId,
    };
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
            "controller:n4m.regressor",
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

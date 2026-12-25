//! Closure of a trained DSL pipeline: the stored recipe is the signed one, and
//! only Methods operators and Methods states take part in a prediction.
use std::collections::BTreeSet;

use dag_ml_core::{
    DslTrainingRecipe, NodeId, NodeKind, PortKind, PortablePredictorPackage,
    DSL_TRAINING_RECIPE_METADATA_KEY, DSL_TRAINING_RECIPE_SCHEMA, GROUP_MODELS_METADATA_KEY,
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    source_id: String,
    pipeline: DslTrainingRecipe,
}

pub(crate) fn validate(config: &Value, package: &PortablePredictorPackage) -> Result<(), String> {
    let config: Config = Deserialize::deserialize(config)
        .map_err(|e: serde_json::Error| format!("invalid DSL pipeline configuration: {e}"))?;
    if config.pipeline.schema != DSL_TRAINING_RECIPE_SCHEMA {
        let schema = config.pipeline.schema;
        return Err(format!("recipe `{schema}` comes from a later version"));
    }
    let campaign = &package.template.campaign;
    let recipe = config.pipeline.signed_value().map_err(|e| e.to_string())?;
    if campaign.metadata.get(DSL_TRAINING_RECIPE_METADATA_KEY) != Some(&recipe) {
        return Err("pipeline choices differ from signed training recipe".into());
    }
    if campaign.data_bindings.is_empty()
        || campaign
            .data_bindings
            .values()
            .flatten()
            .any(|binding| binding.source_ids != [config.source_id.as_str()])
    {
        return Err("pipeline source differs from signed IO binding".into());
    }
    let plans = &package.effective_plan.node_plans;
    let mut methods = std::collections::BTreeMap::new();
    let mut fusions = std::collections::BTreeMap::new();
    let mut joins = BTreeSet::new();
    for node in &package.template.graph.nodes {
        if node.kind == NodeKind::FeatureJoin {
            continue;
        }
        // DAG-ML adds the predictions of the two models of a residual model.
        if let Some(base) = node.metadata.get("residual_base") {
            fusions.insert(&node.id, [base, &node.metadata["residual_learner"]]);
            continue;
        }
        // DAG-ML also joins the predictions of the models of the groups.
        if node.metadata.contains_key(GROUP_MODELS_METADATA_KEY) {
            joins.insert(&node.id);
            continue;
        }
        let method = node
            .operator
            .as_ref()
            .and_then(Value::as_str)
            .and_then(|reference| reference.strip_prefix("n4m:"))
            .filter(|method| node.params.get("method_id").and_then(Value::as_str) == Some(*method))
            .ok_or_else(|| format!("`{}` is not a Methods operator", node.id))?;
        methods.insert(&node.id, method);
    }
    if plans.is_empty()
        || plans
            .values()
            .any(|plan| !plan.controller_id.as_str().starts_with("controller:n4m."))
    {
        return Err("pipeline runs a controller outside Methods".into());
    }
    // A model holds the states of the steps on its target. The learner of a residual
    // model has none: it learns a difference of predictions.
    let edges = &package.template.graph.edges;
    let target_steps = |model: &NodeId| {
        let learner = |[_, learner]: &[&Value; 2]| learner.as_str() == Some(model.as_str());
        let (mut steps, mut node) = (Vec::new(), model);
        while let Some(edge) = edges
            .iter()
            .find(|edge| &edge.target.node_id == node && edge.contract.kind == PortKind::Target)
        {
            node = &edge.source.node_id;
            steps.insert(0, methods.get(node).copied());
        }
        steps.retain(|_| !fusions.values().any(learner));
        steps
    };
    let method_id = |artifact: &dag_ml_core::ArtifactRef| {
        let descriptor = artifact.native_estimator_descriptor.as_ref();
        descriptor.map(|descriptor| descriptor.method_id.clone())
    };
    let predictors = package.predictor_node_ids.iter().collect::<BTreeSet<_>>();
    let mut fitted = BTreeSet::new();
    for refit in &package.execution_bundle.refit_artifacts {
        let artifact = &refit.artifact;
        if crate::methods::target_state_index(artifact).is_some() {
            continue;
        }
        let states = &package.execution_bundle.refit_artifacts;
        let mut on_target = states
            .iter()
            .filter(|state| state.node_id == refit.node_id)
            .filter_map(|state| {
                let index = crate::methods::target_state_index(&state.artifact)?;
                Some((index, method_id(&state.artifact)))
            })
            .collect::<Vec<_>>();
        on_target.sort();
        let on_target = on_target.iter().map(|(_, method)| method.as_deref());
        if artifact.kind != "n4m_estimator"
            || !predictors.contains(&refit.node_id)
            || !fitted.insert(&refit.node_id)
            || method_id(artifact).as_deref() != methods.get(&refit.node_id).copied()
            || !on_target.eq(target_steps(&refit.node_id))
        {
            return Err(format!(
                "the fitted state of `{}` differs from its signed operator",
                refit.node_id
            ));
        }
    }
    let is_fitted = |id: &str| fitted.iter().any(|node| node.as_str() == id);
    if package.output_bindings.iter().any(|output| {
        if joins.contains(&output.node_id) {
            let models = edges
                .iter()
                .filter(|edge| edge.target.node_id == output.node_id);
            let mut models = models.map(|edge| edge.source.node_id.as_str()).peekable();
            return models.peek().is_none() || !models.all(is_fitted);
        }
        fusions.get(&output.node_id).map_or_else(
            || !is_fitted(output.node_id.as_str()),
            |models| !models.iter().all(|id| id.as_str().is_some_and(is_fitted)),
        )
    }) {
        return Err("the pipeline output has no fitted model".into());
    }
    Ok(())
}

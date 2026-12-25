//! Closure of a trained DSL pipeline: the stored recipe is the signed one, and
//! only Methods operators and Methods states take part in a prediction.
use std::collections::BTreeSet;

use dag_ml_core::{
    DslTrainingRecipe, NodeKind, PortablePredictorPackage, DSL_TRAINING_RECIPE_METADATA_KEY,
    DSL_TRAINING_RECIPE_SCHEMA,
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    source_id: String,
    pipeline: DslTrainingRecipe,
}

pub(super) fn validate(config: &Value, package: &PortablePredictorPackage) -> Result<(), String> {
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
    for node in &package.template.graph.nodes {
        if node.kind == NodeKind::FeatureJoin {
            continue;
        }
        // DAG-ML adds the predictions of the two models of a residual model.
        if let Some(base) = node.metadata.get("residual_base") {
            fusions.insert(&node.id, [base, &node.metadata["residual_learner"]]);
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
    let predictors = package.predictor_node_ids.iter().collect::<BTreeSet<_>>();
    let mut fitted = BTreeSet::new();
    for refit in &package.execution_bundle.refit_artifacts {
        let artifact = &refit.artifact;
        if artifact.kind != "n4m_estimator"
            || !predictors.contains(&refit.node_id)
            || !fitted.insert(&refit.node_id)
            || artifact
                .native_estimator_descriptor
                .as_ref()
                .map(|descriptor| descriptor.method_id.as_str())
                != methods.get(&refit.node_id).copied()
        {
            return Err(format!(
                "the fitted state of `{}` differs from its signed operator",
                refit.node_id
            ));
        }
    }
    let is_fitted = |id: &str| fitted.iter().any(|node| node.as_str() == id);
    if package.output_bindings.iter().any(|output| {
        fusions.get(&output.node_id).map_or_else(
            || !is_fitted(output.node_id.as_str()),
            |models| !models.iter().all(|id| id.as_str().is_some_and(is_fitted)),
        )
    }) {
        return Err("the pipeline output has no fitted model".into());
    }
    Ok(())
}

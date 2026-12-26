//! Closure of a trained DSL pipeline: the stored recipe is the signed one, and
//! only operators of Methods or of a host, with their states, take part in a prediction.
use std::collections::BTreeSet;

use crate::methods::{fitted_method_id, is_estimator_artifact, JOINED_SOURCES};
use crate::pipeline_workflow::dsl_repetitions::REPETITIONS;
use crate::pipeline_workflow::dsl_sources::JOINED;
use dag_ml_core::{
    joins_models, DslTrainingRecipe, NodeId, NodeKind, PortKind, PortablePredictorPackage,
    DSL_TRAINING_RECIPE_METADATA_KEY, DSL_TRAINING_RECIPE_SCHEMA,
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    /// Empty when the pipeline reads several sources, or the only one with its repetitions.
    source_id: String,
    pipeline: DslTrainingRecipe,
    /// The schema of each source, when the pipeline reads several.
    #[serde(default)]
    sources: Vec<Value>,
    /// The number of repetitions of each sample. `sources` then has one schema for each.
    repetitions: Option<usize>,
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
    let count = campaign.metadata.get(REPETITIONS).and_then(Value::as_u64);
    if count != config.repetitions.map(|count| count as u64) {
        return Err("the repetitions of the pipeline differ from the signed ones".into());
    }
    let one = config.sources.len() == 1;
    let source_id = match config.sources.as_slice() {
        [] if count.is_none() => config.source_id.as_str(),
        [source] if count.is_some() => source["name"].as_str().unwrap_or_default(),
        [_, _, ..] if count.is_some() || config.source_id.is_empty() => JOINED,
        _ => return Err("a pipeline of several sources has no `source_id`".into()),
    };
    if campaign.data_bindings.is_empty()
        || campaign
            .data_bindings
            .values()
            .flatten()
            .any(|binding| binding.source_ids != [source_id])
    {
        return Err("pipeline source differs from signed IO binding".into());
    }
    let signed = campaign.metadata.get(JOINED_SOURCES);
    let signed = signed.and_then(Value::as_array).into_iter().flatten();
    let signed = signed.map(|source| (&source["name"], &source["columns"]));
    let stored = config.sources.iter().filter(|_| !one);
    if !signed.eq(stored.map(|source| (&source["name"], &source["shape"][1]))) {
        return Err("the sources of the pipeline differ from the signed ones".into());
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
        // DAG-ML also joins the predictions of the models of the branches.
        if joins_models(node) {
            joins.insert(&node.id);
            continue;
        }
        let method = node
            .operator
            .as_ref()
            .and_then(Value::as_str)
            .map(|reference| reference.strip_prefix("n4m:").unwrap_or(reference))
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
                Some((index, fitted_method_id(&state.artifact)))
            })
            .collect::<Vec<_>>();
        on_target.sort();
        let on_target = on_target.iter().map(|(_, method)| *method);
        if !is_estimator_artifact(artifact)
            || !predictors.contains(&refit.node_id)
            || !fitted.insert(&refit.node_id)
            || fitted_method_id(artifact) != methods.get(&refit.node_id).copied()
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

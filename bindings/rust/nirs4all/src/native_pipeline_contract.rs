//! Pure product recipe/envelope contracts, reusable in CPU and WASM bindings.
use dag_ml_core::{PortablePredictorPackage, TrainingOutcome};
use serde_json::Value;

use crate::run_states::RUN_RECORD_VERSION;

pub use crate::methods_contracts::{NativePipelineRecipe, NativePipelineStep};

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
    let stack = record["schema"] == "nirs4all.native-stack.v1";
    let dsl = record["schema"] == DSL_PIPELINE_SCHEMA;
    // Release 1.10 wrote version 1, without `states`, and had no recipe in the DSL.
    let former = !dsl && record["schema_version"] == 1;
    let keys = [
        "schema",
        "schema_version",
        "config",
        "training_outcome",
        "package",
    ];
    if record.as_object().is_none_or(|o| {
        let more = ["results", "other_refits", "charts"];
        let more = more.iter().filter(|key| dsl && o.contains_key(**key));
        let count = keys.len() + usize::from(!former) + more.count();
        let states = former || o.get("states").is_some_and(Value::is_object);
        o.len() != count || !states || keys.iter().any(|k| !o.contains_key(*k))
    }) || (!stack && !dsl && record["schema"] != "nirs4all.native-pipeline.v1")
        || !former && record["schema_version"] != RUN_RECORD_VERSION
    {
        return Err("unsupported native pipeline envelope, or one of a later version".into());
    }
    if record["package"].is_null() {
        return Err(
            "this run has no fitted model: its recipe has `refit: false`. Run the recipe with \
             `refit: true` to predict with it or to save it"
                .into(),
        );
    }
    for other in record["other_refits"].as_array().into_iter().flatten() {
        validate_pipeline(other)?;
    }
    let (outcome, package) = crate::run_states::trained(record)?;
    validate_parts(record, &outcome, &package)?;
    Ok((outcome, package))
}

/// The rules of a record whose outcome and package DAG-ML has read.
pub(crate) fn validate_parts(
    record: &Value,
    outcome: &TrainingOutcome,
    package: &PortablePredictorPackage,
) -> Result<(), String> {
    let stack = record["schema"] == "nirs4all.native-stack.v1";
    let dsl = record["schema"] == DSL_PIPELINE_SCHEMA;
    crate::methods_contracts::validate_methods_training_controls(outcome)
        .map_err(|e| e.to_string())?;
    if package.training_outcome != outcome.to_reference().map_err(|e| e.to_string())?
        || package.execution_bundle != outcome.execution_bundle
        || package.effective_plan != outcome.effective_plan
    {
        return Err("pipeline package differs from its native training outcome".into());
    }
    let config = &record["config"];
    if dsl {
        return dsl::validate(config, package);
    }
    if stack {
        let campaign = &package.template.campaign;
        if config
            .as_object()
            .is_none_or(|o| o.len() != 2 || !o.contains_key("stack"))
            || campaign.metadata.get("native_stack_recipe") != Some(&config["stack"])
            || campaign
                .data_bindings
                .values()
                .flatten()
                .any(|b| b.source_ids.len() != 1 || config["source_id"] != b.source_ids[0])
        {
            return Err("stack or source differs from signed recipe".into());
        }
        let bases = config["stack"]["bases"]
            .as_array()
            .ok_or("missing stack bases")?;
        let nodes = &package.template.graph.nodes;
        if bases.len() < 2
            || nodes.len() != bases.len() + 1
            || nodes.last().is_none_or(|n| {
                n.id.as_str() != "model:ridge"
                    || n.params.get("ridge_lambda") != config["stack"].get("ridge_lambda")
                    || n.metadata
                        .get("dsl_inner_cv")
                        .and_then(|cv| cv.get("n_splits"))
                        != config["stack"].get("inner_folds")
            })
        {
            return Err("stack differs from fitted graph".into());
        }
        let targets = &package
            .output_bindings
            .first()
            .ok_or("missing stack output")?
            .target_names;
        for (i, (base, node)) in bases.iter().zip(nodes).enumerate() {
            let step: NativePipelineStep =
                serde_json::from_value(base.clone()).map_err(|e| e.to_string())?;
            if node.id.as_str() != format!("model:base:{i:020}")
                || step.role != "regressor"
                || node.params != step.bound_params(targets)?
            {
                return Err("stack base differs from fitted graph".into());
            }
        }
        return Ok(());
    }
    let recipe: NativePipelineRecipe =
        serde_json::from_value(config["pipeline"].clone()).map_err(|e| e.to_string())?;
    if recipe.steps.is_empty()
        || recipe.steps.len() > 32
        || recipe.candidates.is_empty()
        || recipe.candidates.len() > 32
    {
        return Err("invalid native recipe dimensions".into());
    }
    if config
        .as_object()
        .is_none_or(|o| o.len() != 2 || !o.contains_key("source_id") || !o.contains_key("pipeline"))
        || package
            .template
            .campaign
            .metadata
            .get("native_pipeline_recipe")
            != Some(&config["pipeline"])
    {
        return Err("pipeline choices differ from signed training recipe".into());
    }
    validate_recipe_closure(record, &recipe)?;
    let sources: Vec<_> = package
        .template
        .campaign
        .data_bindings
        .values()
        .flatten()
        .flat_map(|b| b.source_ids.iter())
        .collect();
    if sources.len() != 1 || config["source_id"].as_str() != Some(sources[0].as_str()) {
        return Err("pipeline source differs from signed IO binding".into());
    }
    if package
        .execution_bundle
        .refit_artifacts
        .iter()
        .any(|r| r.artifact.kind != "n4m_estimator")
    {
        return Err("native pipeline accepts only native N4ME estimator states".into());
    }
    Ok(())
}

/// Native parse/validation preserves uint64 values before any host presentation.
pub fn parse_native_pipeline_record(input: &str) -> Result<Value, String> {
    let record: Value = serde_json::from_str(input).map_err(|e| e.to_string())?;
    validate_pipeline(&record)?;
    Ok(record)
}

/// The public recipe is executable on retrain: bind it to the actual native DAG,
/// rather than treating matching metadata as proof of the execution contract.
fn validate_recipe_closure(record: &Value, recipe: &NativePipelineRecipe) -> Result<(), String> {
    let fail = || "pipeline graph differs from signed training recipe".to_string();
    let package = &record["package"];
    let graph = &package["template"]["graph"];
    let nodes = graph["nodes"].as_array().ok_or_else(fail)?;
    let edges = graph["edges"].as_array().ok_or_else(fail)?;
    let plans = package["effective_plan"]["node_plans"]
        .as_object()
        .ok_or_else(fail)?;
    let artifacts = package["execution_bundle"]["refit_artifacts"]
        .as_array()
        .ok_or_else(fail)?;
    let steps = recipe.graph_steps();
    let campaign = &package["template"]["campaign"];
    let invocation = &campaign["split_invocation"];
    if let Some(split) = recipe.splitter() {
        if invocation["controller_id"] != "controller:n4m.splitter"
            || invocation["params"] != serde_json::json!(split.controller_params()?)
            || invocation["split_record"]["method_id"] != split.method_id
        {
            return Err(fail());
        }
    } else if !invocation["controller_id"].is_null() {
        return Err(fail());
    }
    if !recipe.has_model()
        || steps.is_empty()
        || nodes.len() != steps.len()
        || edges.len() + 1 != nodes.len()
        || plans.len() != nodes.len()
        || artifacts.len()
            != steps
                .iter()
                .filter(|s| !matches!(s.role.as_str(), "sample_filter" | "augmenter"))
                .count()
    {
        return Err(fail());
    }
    let last = nodes.len() - 1;
    let names = package["template"]["campaign"]["metadata"]
        .get("native_pipeline_target_names")
        .map(|v| serde_json::from_value::<Vec<String>>(v.clone()))
        .transpose()
        .map_err(|_| fail())?
        .unwrap_or_default();
    let mut ids = Vec::with_capacity(nodes.len());
    for (i, step) in steps.iter().enumerate() {
        let final_node = i == last;
        if (final_node && !matches!(step.role.as_str(), "regressor" | "classifier"))
            || (!final_node
                && !matches!(
                    step.role.as_str(),
                    "transformer" | "selector" | "sample_filter" | "augmenter"
                ))
            || step.method_id.is_empty()
            || step.params.contains_key("method_id")
            || step.params.contains_key("unsafe_flags")
            || (!final_node && step.params.contains_key("native_target_index"))
        {
            return Err(fail());
        }
        let id = if final_node {
            "model:pls".to_string()
        } else {
            format!("transform:{i}")
        };
        let params = step.bound_params(&names)?;
        let params = serde_json::to_value(params).map_err(|_| fail())?;
        let node = &nodes[i];
        let plan = plans.get(&id).ok_or_else(fail)?;
        let controller = format!("controller:n4m.{}", step.role);
        if node["id"] != id
            || node["kind"]
                != match step.role.as_str() {
                    "sample_filter" => "exclude",
                    "augmenter" => "augmentation",
                    _ if final_node => "model",
                    _ => "transform",
                }
            || node["operator"] != format!("n4m:{}", step.method_id)
            || node["params"] != params
            || plan["controller_id"] != controller
        {
            return Err(fail());
        }
        if !final_node && plan["params"] != params {
            return Err(fail());
        }
        if final_node
            && !recipe.candidates.iter().any(|candidate| {
                if candidate.contains_key("method_id")
                    || candidate.contains_key("unsafe_flags")
                    || candidate.contains_key("native_target_index")
                {
                    return false;
                }
                let Ok(mut effective) = step.bound_params(&names) else {
                    return false;
                };
                effective.extend(candidate.clone());
                effective.insert("method_id".into(), Value::String(step.method_id.clone()));
                serde_json::to_value(effective).is_ok_and(|value| value == plan["params"])
            })
        {
            return Err(fail());
        }
        let matching: Vec<_> = artifacts
            .iter()
            .filter(|artifact| artifact["node_id"] == id)
            .collect();
        if step.role == "augmenter"
            && (step.augmentation_policy.is_none()
                || campaign["shape_plans"][&id]["augmentation_policy"]
                    != serde_json::json!(step.augmentation_policy))
        {
            return Err(fail());
        }
        if matches!(step.role.as_str(), "sample_filter" | "augmenter") {
            if !matching.is_empty() {
                return Err(fail());
            }
        } else if matching.len() != 1
            || matching[0]["controller_id"] != controller
            || matching[0]["artifact"]["native_estimator_descriptor"]["method_id"] != step.method_id
        {
            return Err(fail());
        }
        ids.push(id);
    }
    for (i, edge) in edges.iter().enumerate() {
        let expected = serde_json::json!({
            "source": {"node_id": ids[i], "port_name": "x_out"},
            "target": {"node_id": ids[i+1], "port_name": "x"},
            "contract": {"kind":"data", "representation":"tabular_numeric",
                "requires_oof":false,"requires_fold_alignment":true,"propagates_lineage":true}
        });
        if edge != &expected {
            return Err(fail());
        }
    }
    let choices: Vec<_> = recipe.candidates.iter().enumerate().map(|(i, params)| {
        let overrides = if params.is_empty() { vec![] } else {
            vec![serde_json::json!({"node_id":"model:pls", "params":params})]
        };
        serde_json::json!({"label":format!("candidate_{i}"), "value":i, "param_overrides":overrides})
    }).collect();
    let expected_generation = serde_json::json!({"strategy":"cartesian",
        "dimensions":[{"name":"native_model_params", "choices":choices}],
        "max_variants":recipe.candidates.len()});
    let mut generation = package["template"]["campaign"]["generation"].clone();
    // Native serializers may omit default empty overrides and null optional
    // subsequences. Normalize these defaults, while rejecting nonempty closure
    // extensions through exact equality below.
    if let Some(dimensions) = generation["dimensions"].as_array_mut() {
        for dimension in dimensions {
            if let Some(choices) = dimension["choices"].as_array_mut() {
                for choice in choices {
                    if let Some(object) = choice.as_object_mut() {
                        object
                            .entry("param_overrides")
                            .or_insert_with(|| serde_json::json!([]));
                        if object.get("active_subsequence").is_some_and(Value::is_null) {
                            object.remove("active_subsequence");
                        }
                    }
                }
            }
        }
    }
    if generation != expected_generation {
        return Err(fail());
    }
    let bindings = package["template"]["campaign"]["data_bindings"]
        .as_object()
        .ok_or_else(fail)?;
    if bindings.len() != 1
        || bindings
            .get(&ids[0])
            .and_then(Value::as_array)
            .is_none_or(|b| b.len() != 1 || b[0]["node_id"] != ids[0] || b[0]["input_name"] != "x")
    {
        return Err(fail());
    }
    let outputs = package["output_bindings"].as_array().ok_or_else(fail)?;
    let kind = if steps[last].role == "classifier" {
        "class_label"
    } else {
        "regression_point"
    };
    if outputs.len() != 1
        || outputs[0]["node_id"] != "model:pls"
        || outputs[0]["port_name"] != "oof"
        || outputs[0]["prediction_kind"] != kind
        || outputs[0]["refit_strategy"] != "refit_one"
    {
        return Err(fail());
    }
    let mut predictor_ids: Vec<_> = package["predictor_node_ids"]
        .as_array()
        .ok_or_else(fail)?
        .iter()
        .map(|value| value.as_str().ok_or_else(fail))
        .collect::<Result<_, _>>()?;
    predictor_ids.sort_unstable();
    ids.sort_unstable();
    if predictor_ids != ids.iter().map(String::as_str).collect::<Vec<_>>() {
        return Err(fail());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::BTreeMap;

    fn fixture() -> (Value, NativePipelineRecipe) {
        let recipe = NativePipelineRecipe {
            steps: vec![NativePipelineStep {
                method_id: "models.regularized.ridge".into(),
                role: "regressor".into(),
                params: BTreeMap::new(),
                fit_inputs: BTreeMap::new(),
                allow_training_rows_in_artifact: false,
                augmentation_policy: None,
            }],
            candidates: vec![BTreeMap::new()],
        };
        let params = json!({"method_id":"models.regularized.ridge"});
        let record = json!({"package":{
            "template":{
                "graph":{"nodes":[{"id":"model:pls","kind":"model",
                    "operator":"n4m:models.regularized.ridge","params":params}],"edges":[]},
                "campaign":{"data_bindings":{"model:pls":[{"node_id":"model:pls","input_name":"x"}]},
                    "generation":{"strategy":"cartesian","dimensions":[{"name":"native_model_params",
                        "choices":[{"label":"candidate_0","value":0,"param_overrides":[]}]}],"max_variants":1}}
            },
            "effective_plan":{"node_plans":{"model:pls":{"controller_id":"controller:n4m.regressor","params":params}}},
            "execution_bundle":{"refit_artifacts":[{"node_id":"model:pls","controller_id":"controller:n4m.regressor",
                "artifact":{"native_estimator_descriptor":{"method_id":"models.regularized.ridge"}}}]},
            "output_bindings":[{"node_id":"model:pls","port_name":"oof","prediction_kind":"regression_point","refit_strategy":"refit_one"}],
            "predictor_node_ids":["model:pls"]
        }});
        (record, recipe)
    }

    #[test]
    fn closure_binds_retrain_recipe_to_execution_not_matching_metadata() {
        let (record, recipe) = fixture();
        validate_recipe_closure(&record, &recipe).unwrap();
        let mut omitted = record.clone();
        omitted["package"]["template"]["campaign"]["generation"]["dimensions"][0]["choices"][0]
            .as_object_mut()
            .unwrap()
            .remove("param_overrides");
        validate_recipe_closure(&omitted, &recipe).unwrap();
        let mut changed = recipe.clone();
        changed.steps[0].method_id = "models.pls.pls_nipals".into();
        assert!(validate_recipe_closure(&record, &changed).is_err());
        let mut changed = recipe.clone();
        changed.candidates[0].insert("alpha".into(), json!(9));
        assert!(validate_recipe_closure(&record, &changed).is_err());
        for path in [
            "/package/template/graph/nodes/0/operator",
            "/package/effective_plan/node_plans/model:pls/controller_id",
            "/package/execution_bundle/refit_artifacts/0/artifact/native_estimator_descriptor/method_id",
            "/package/output_bindings/0/node_id",
        ] {
            let mut tampered = record.clone();
            *tampered.pointer_mut(path).unwrap() = json!("forged");
            assert!(validate_recipe_closure(&tampered, &recipe).is_err(), "{path}");
        }
        let mut duplicated = record.clone();
        let artifact = duplicated["package"]["execution_bundle"]["refit_artifacts"][0].clone();
        duplicated["package"]["execution_bundle"]["refit_artifacts"]
            .as_array_mut()
            .unwrap()
            .push(artifact);
        assert!(validate_recipe_closure(&duplicated, &recipe).is_err());
    }
}

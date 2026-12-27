use dag_ml_core::artifact_facets::*;
use dag_ml_core::Result;
use dag_ml_core::{ArtifactBackend, RefitArtifactRecord};
use dag_ml_core::{DagMlError, ExecutionPlan};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeSet;
fn role_refuse<T>(message: &str) -> Result<T> {
    Err(DagMlError::RuntimeValidation(message.into()))
}
#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MethodsRolePipelinePayload {
    schema: String,
    node_id: String,
    params_fingerprint: String,
    target_names: Vec<String>,
    steps: Vec<MethodsRolePipelineStep>,
    feature_names: Vec<String>,
    states: Vec<Vec<u8>>,
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MethodsRolePipelineStep {
    #[serde(default)]
    class: Option<String>,
    #[serde(default, rename = "methodId")]
    method_id: Option<String>,
    #[serde(default)]
    params: serde_json::Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MethodsRolePipelinePayloadV2 {
    schema: String,
    controller_version: String,
    recipe_profile: String,
    node_id: String,
    params_fingerprint: String,
    target_names: Vec<String>,
    steps: Value,
    feature_names: Vec<String>,
    states: Vec<Vec<u8>>,
}

fn is_wasm_pipeline_steps_v2(record: &RefitArtifactRecord) -> bool {
    record.artifact.plugin.as_deref() == Some("dagml.methods.wasm.regression")
        && record.artifact.plugin_version.as_deref() == Some("1.1.0")
        && record.artifact.controller_id.as_str() == "controller:methods.wasm.regression"
        && record.controller_id.as_str() == "controller:methods.wasm.regression"
}

fn pipeline_steps_v1(value: &Value) -> Result<Vec<MethodsRolePipelineStep>> {
    let steps = value
        .as_array()
        .filter(|steps| !steps.is_empty())
        .ok_or_else(|| {
            DagMlError::RuntimeValidation("pipeline_steps_v1 needs a nonempty recipe".into())
        })?;
    for step in steps {
        let Some(step) = step.as_object() else {
            return role_refuse("pipeline_steps_v1 step must be an object");
        };
        let nonempty_text = |key| {
            step.get(key)
                .and_then(Value::as_str)
                .is_some_and(|value| !value.is_empty())
        };
        let has_exclusive_declaration = (nonempty_text("class") && !step.contains_key("methodId"))
            || (nonempty_text("methodId") && !step.contains_key("class"));
        if step
            .keys()
            .any(|key| !matches!(key.as_str(), "class" | "methodId" | "params"))
            || !has_exclusive_declaration
            || step.get("params").is_some_and(|params| {
                params
                    .as_object()
                    .is_none_or(|params| params.contains_key("pipeline_steps_v1"))
            })
        {
            return role_refuse("pipeline_steps_v1 steps need one nonempty class/methodId and optional params object without the reserved recipe key");
        }
    }
    Ok(serde_json::from_value(value.clone())?)
}

fn decode_wasm_pipeline_steps_v2(bytes: &[u8]) -> Result<MethodsRolePipelinePayloadV2> {
    let saved: MethodsRolePipelinePayloadV2 = serde_json::from_slice(bytes)?;
    if saved.schema != "dagml.methods.regression.v2"
        || saved.controller_version != "1.1.0"
        || saved.recipe_profile != "pipeline_steps.v1"
    {
        return role_refuse(
            "RolePipeline v2 requires the exact WASM 1.1.0 pipeline_steps.v1 profile",
        );
    }
    Ok(saved)
}

pub(crate) fn validate_methods_role_pipeline_recipe(
    record: &RefitArtifactRecord,
    bytes: &[u8],
    plan: &ExecutionPlan,
) -> Result<()> {
    let node = plan.node_plans.get(&record.node_id).ok_or_else(|| {
        DagMlError::RuntimeValidation("RolePipeline has no effective node plan".into())
    })?;
    if record.controller_id.as_str()
        == crate::methods_contracts::METHODS_NATIVE_REGRESSION_CONTROLLER
    {
        if record.artifact.plugin.as_deref()
            != Some(crate::methods_contracts::METHODS_NATIVE_REGRESSION_PLUGIN)
        {
            return role_refuse("native PLS wrapper must retain its native owner identity");
        }
        crate::methods_contracts::phase_controls::validate_native_pls_phase_plan(plan)?;
        let expected = crate::methods_contracts::NativePlsRoleParams::from_params(&node.params)?
            .recipe(dag_ml_core::Phase::Refit);
        let saved: MethodsRolePipelinePayload = serde_json::from_slice(bytes)?;
        let expected: Vec<MethodsRolePipelineStep> =
            serde_json::from_value(serde_json::to_value(expected)?)?;
        if saved.steps != expected || record.params_fingerprint != node.params_fingerprint {
            return role_refuse(
                "native PLS RAW recipe differs from the validated effective REFIT phase",
            );
        }
        return Ok(());
    }
    let graph_node = plan
        .graph_plan
        .graph
        .nodes
        .iter()
        .find(|node| node.id == record.node_id)
        .ok_or_else(|| {
            DagMlError::RuntimeValidation("RolePipeline has no effective graph operator".into())
        })?;
    let operator = graph_node.operator.as_ref().ok_or_else(|| {
        DagMlError::RuntimeValidation("RolePipeline has no explicit graph operator".into())
    })?;
    let kind = operator
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            DagMlError::RuntimeValidation("RolePipeline graph operator has no native type".into())
        })?;
    if is_wasm_pipeline_steps_v2(record) {
        if node.controller_id != record.controller_id
            || node.controller_version != "1.1.0"
            || kind != "N4mRolePipeline"
        {
            return role_refuse("RolePipeline v2 requires its exact effective WASM 1.1.0 controller and N4mRolePipeline operator");
        }
        let base = node.params.get("pipeline_steps_v1").ok_or_else(|| {
            DagMlError::RuntimeValidation(
                "RolePipeline v2 requires explicit node.params.pipeline_steps_v1".into(),
            )
        })?;
        let mut expected = pipeline_steps_v1(base)?;
        if operator.get("steps").is_some_and(|steps| steps != base) {
            return role_refuse(
                "RolePipeline operator.steps differs from its base pipeline_steps_v1 recipe",
            );
        }
        let last = expected.last_mut().expect("nonempty recipe checked above");
        last.params.extend(
            node.params
                .iter()
                .filter(|(key, _)| key.as_str() != "pipeline_steps_v1")
                .map(|(key, value)| (key.clone(), value.clone())),
        );
        let saved = decode_wasm_pipeline_steps_v2(bytes)?;
        if pipeline_steps_v1(&saved.steps)? != expected
            || record.params_fingerprint != node.params_fingerprint
        {
            return role_refuse("RolePipeline saved recipe differs from its effective graph and selected parameters");
        }
        return Ok(());
    }
    let mut expected: Vec<MethodsRolePipelineStep> = if kind == "N4mRolePipeline" {
        serde_json::from_value(operator.get("steps").cloned().ok_or_else(|| {
            DagMlError::RuntimeValidation("RolePipeline graph operator has no steps".into())
        })?)?
    } else if kind.strip_prefix("n4m:").is_some_and(|id| !id.is_empty()) {
        vec![MethodsRolePipelineStep {
            class: Some(kind.into()),
            method_id: None,
            params: serde_json::Map::new(),
        }]
    } else {
        return role_refuse(
            "RolePipeline graph operator is outside the native Methods recipe profile",
        );
    };
    let last = expected.last_mut().ok_or_else(|| {
        DagMlError::RuntimeValidation("RolePipeline planned recipe is empty".into())
    })?;
    // This is the controller's declarative rule, not a numerical lowerer:
    // selected effective node parameters override only the final recipe step.
    last.params.extend(
        node.params
            .iter()
            .map(|(key, value)| (key.clone(), value.clone())),
    );
    let saved: MethodsRolePipelinePayload = serde_json::from_slice(bytes)?;
    if saved.steps != expected || record.params_fingerprint != node.params_fingerprint {
        return role_refuse(
            "RolePipeline saved recipe differs from its effective graph and selected parameters",
        );
    }
    Ok(())
}

/// Validate the declarative wrapper without interpreting Methods estimator bytes.
/// Model hydration and numerical validation remain controller/Methods-owned.
pub(crate) fn validate_role_payload(record: &RefitArtifactRecord, bytes: &[u8]) -> Result<()> {
    let artifact = &record.artifact;
    artifact.validate_portable()?;
    let wasm_v2 = is_wasm_pipeline_steps_v2(record);
    let regression_v1 = matches!(
        artifact.plugin.as_deref(),
        Some(
            "dagml.methods.wasm.regression"
                | "dagml.methods.python.regression"
                | "dagml.methods.native.regression"
        )
    ) && artifact.plugin_version.as_deref() == Some("1.0.0");
    if artifact.kind != "methods_role_pipeline"
        || artifact.backend != Some(ArtifactBackend::Raw)
        || !(wasm_v2 || regression_v1)
        || artifact.native_predictor_descriptor.is_some()
        || artifact.native_estimator_descriptor.is_some()
        || bytes.is_empty()
    {
        return role_refuse("Archive V2 requires the trusted Methods RolePipeline RAW codec");
    }
    if artifact.plugin.as_deref()
        == Some(crate::methods_contracts::METHODS_NATIVE_REGRESSION_PLUGIN)
        && (artifact.controller_id.as_str()
            != crate::methods_contracts::METHODS_NATIVE_REGRESSION_CONTROLLER
            || record.controller_id.as_str()
                != crate::methods_contracts::METHODS_NATIVE_REGRESSION_CONTROLLER)
    {
        return role_refuse("native PLS RAW plugin requires its exact native controller owner");
    }
    if artifact.plugin.as_deref() == Some("dagml.methods.python.regression")
        && (artifact.controller_id.as_str() != "controller:methods.python.regression"
            || record.controller_id.as_str() != "controller:methods.python.regression")
    {
        return role_refuse("Python Methods RAW plugin requires its exact Python controller owner");
    }
    let raw = facet_sha256(bytes);
    if artifact.content_fingerprint.as_deref() != Some(raw.as_str())
        || artifact.size_bytes != Some(bytes.len() as u64)
        || artifact.uri.as_deref() != Some(format!("artifacts/{raw}.json").as_str())
    {
        return role_refuse(
            "Archive V2 RolePipeline URI, size and raw SHA-256 must exactly bind its bytes",
        );
    }
    let text = std::str::from_utf8(bytes).map_err(|error| {
        DagMlError::RuntimeValidation(format!("RolePipeline payload is not UTF-8: {error}"))
    })?;
    dag_ml_core::canonical::parse_typed_json(text).map_err(|error| {
        DagMlError::RuntimeValidation(format!(
            "RolePipeline payload is outside strict TCV1: {error}"
        ))
    })?;
    let payload: MethodsRolePipelinePayload = if wasm_v2 {
        let saved = decode_wasm_pipeline_steps_v2(bytes)?;
        MethodsRolePipelinePayload {
            schema: saved.schema,
            node_id: saved.node_id,
            params_fingerprint: saved.params_fingerprint,
            target_names: saved.target_names,
            steps: pipeline_steps_v1(&saved.steps)?,
            feature_names: saved.feature_names,
            states: saved.states,
        }
    } else {
        serde_json::from_str(text)?
    };
    let unique_text = |values: &[String]| {
        !values.is_empty()
            && values.iter().all(|value| !value.is_empty())
            && values.iter().collect::<BTreeSet<_>>().len() == values.len()
    };
    if (!wasm_v2 && payload.schema != "dagml.methods.regression.v1")
            || payload.node_id != record.node_id.as_str()
            || payload.params_fingerprint != record.params_fingerprint
            || !unique_text(&payload.target_names)
            || !unique_text(&payload.feature_names)
            || payload.steps.is_empty()
            // n4m_role_pipeline_create/import_states use int32_t counts;
            // the separate N4MP wire format's 256-step cap does not apply.
            || i32::try_from(payload.steps.len()).is_err()
            || payload.steps.len() != payload.states.len()
            || payload
                .states
                .iter()
                .any(|state| !state.starts_with(b"N4ME"))
    {
        return role_refuse("Archive V2 RolePipeline wrapper does not bind a complete native recipe and state sequence");
    }
    for step in &payload.steps {
        // Each state is N4ME, whose method-id reader limits names to
        // 256 bytes. Parameter counts instead belong to each MethodSpec.
        let valid = match (&step.class, &step.method_id) {
            (Some(class), None) => class
                .strip_prefix("n4m:")
                .is_some_and(|id| !id.is_empty() && id.len() <= 256),
            (None, Some(id)) => !id.is_empty() && id.len() <= 256,
            _ => false,
        };
        if !valid {
            return role_refuse(
                "Archive V2 RolePipeline steps must be explicit native Methods declarations",
            );
        }
    }
    Ok(())
}

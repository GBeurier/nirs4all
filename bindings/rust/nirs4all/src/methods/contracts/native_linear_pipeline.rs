//! Portable request construction for the bounded single-source native linear pipeline.
//!
//! Shared by canonical IO training and native pipeline requests. Preserve IDs,
//! policies, ordering and serialization: they are part of the request fingerprint.
//! IO/Core extract facts; hosts supply catalog-derived controller manifests.
//! This module neither accesses buffers nor configures a Methods runtime.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use dag_ml_core::{
    admit_fold_set, ControllerManifest, DataBinding, ExternalDataPlanEnvelope, FoldId,
    FoldPartitionMode, FoldSet, GraphSpec, LeakageUnitPolicy, NodeId, Phase, SampleRelationSet,
    SplitUnit, TrainingDataIdentity, TrainingRequest, TRAINING_REQUEST_SCHEMA_VERSION,
};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativePipelineStep {
    pub method_id: String,
    pub role: String,
    #[serde(default)]
    pub params: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fit_inputs: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_training_rows_in_artifact: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub augmentation_policy: Option<dag_ml_core::policy::AugmentationPolicy>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativePipelineRecipe {
    pub steps: Vec<NativePipelineStep>,
    pub candidates: Vec<BTreeMap<String, Value>>,
}

impl NativePipelineStep {
    pub fn bound_params(&self, targets: &[String]) -> Result<BTreeMap<String, Value>, String> {
        let mut params = self.controller_params()?;
        if matches!(self.role.as_str(), "regressor" | "classifier") {
            if let Some(name) = self
                .fit_inputs
                .get("y")
                .or_else(|| self.fit_inputs.get("labels"))
                .and_then(|v| v["target"].as_str())
            {
                let index = targets
                    .iter()
                    .position(|v| v == name)
                    .ok_or_else(|| format!("unknown target {name}"))?;
                if let Some(declared) = params.get("native_target_index") {
                    if *declared != index {
                        return Err("target identity and native_target_index disagree".into());
                    }
                } else if targets.len() > 1 {
                    params.insert("native_target_index".into(), json!(index));
                }
            }
        }
        Ok(params)
    }

    pub fn controller_params(&self) -> Result<BTreeMap<String, Value>, String> {
        let mut params = self.params.clone();
        if params.contains_key("method_id") || params.contains_key("unsafe_flags") {
            return Err(
                "method_id and unsafe_flags cannot be overridden by user parameters".into(),
            );
        }
        if !self.fit_inputs.is_empty()
            && params
                .insert(
                    super::METHODS_ESTIMATOR_FIT_INPUTS_PARAM.into(),
                    json!(self.fit_inputs),
                )
                .is_some()
        {
            return Err("duplicate fit input declarations".into());
        }
        if self.allow_training_rows_in_artifact {
            params.insert(
                "unsafe_flags".into(),
                json!(["allow_training_rows_in_artifact"]),
            );
        }
        params.insert("method_id".into(), json!(self.method_id));
        Ok(params)
    }
}

impl NativePipelineRecipe {
    /// Rewrite step parameters and the terminal step's candidates in their
    /// Methods-declared types (see [`super::N4mManifestMethod::typed_params`])
    /// before the recipe is lowered and fingerprinted.
    pub fn type_params(&mut self, manifest: &super::N4mManifest) -> Result<(), String> {
        let method = |id: &str| {
            manifest
                .methods
                .iter()
                .find(|m| m.method_id == id)
                .ok_or_else(|| format!("unknown native method {id}"))
        };
        for step in &mut self.steps {
            step.params = method(&step.method_id)?.typed_params(&step.params);
        }
        if let Some(last) = self.steps.last() {
            let method = method(&last.method_id)?;
            for candidate in &mut self.candidates {
                *candidate = method.typed_params(candidate);
            }
        }
        Ok(())
    }

    /// The `fit_inputs` of every step and candidate.
    fn fit_input_maps(&self) -> impl Iterator<Item = Value> + '_ {
        self.steps
            .iter()
            .filter(|step| !step.fit_inputs.is_empty())
            .map(|step| json!(step.fit_inputs))
            .chain(
                self.steps
                    .iter()
                    .map(|step| &step.params)
                    .chain(&self.candidates)
                    .filter_map(|params| {
                        params
                            .get(super::METHODS_ESTIMATOR_FIT_INPUTS_PARAM)
                            .cloned()
                    }),
            )
    }

    /// The source that the steps fit against, by its position in the record.
    /// One pipeline reads one reference.
    pub(crate) fn target_source(&self) -> Result<Option<usize>, String> {
        let mut declared = BTreeSet::new();
        for fit_inputs in self.fit_input_maps() {
            if let Some(source) = fit_inputs.get("target_source") {
                declared.insert(
                    source
                        .as_u64()
                        .filter(|source| *source < 2)
                        .ok_or("target_source must be 0 or 1")? as usize,
                );
            }
        }
        if declared.len() > 1 {
            return Err("every step of a pipeline must name the same target_source".into());
        }
        Ok(declared.pop_first())
    }

    /// Name the host operands that no step or candidate reads. A fit without
    /// the caller's weights or groups looks like one that used them.
    pub(crate) fn unused_operands(
        &self,
        supplied: &super::MethodsDatasetOperands,
    ) -> Result<Vec<String>, String> {
        use super::{AxisRef, Columns, FitDeclarations, RowOperand};
        fn column<T>(operand: &Option<RowOperand<T>>) -> Option<&str> {
            match operand {
                Some(RowOperand::Metadata(name)) => Some(name),
                _ => None,
            }
        }
        let mut used = BTreeSet::new();
        for fit_inputs in self.fit_input_maps() {
            let read: FitDeclarations =
                serde_json::from_value(fit_inputs).map_err(|e| e.to_string())?;
            for name in [
                column(&read.sample_weight),
                column(&read.groups),
                column(&read.fold_ids),
                column(&read.external_parameter),
            ]
            .into_iter()
            .flatten()
            {
                used.insert(format!("metadata.{name}"));
            }
            for name in [&read.target_domain, &read.target_partition]
                .into_iter()
                .flatten()
            {
                used.insert(format!("domains.{name}"));
            }
            if matches!(read.feature_groups, Some(Columns::Source { source: true })) {
                used.insert("feature_groups".into());
            }
            if matches!(read.axis, Some(AxisRef::Source { source: true, .. })) {
                used.insert("axis".into());
            }
        }
        Ok(supplied
            .metadata
            .keys()
            .map(|name| format!("metadata.{name}"))
            .chain(
                supplied
                    .domains
                    .keys()
                    .map(|name| format!("domains.{name}")),
            )
            .chain((!supplied.feature_groups.is_empty()).then(|| "feature_groups".into()))
            .chain(supplied.axis.is_some().then(|| "axis".into()))
            .filter(|name| !used.contains(name))
            .collect())
    }

    /// Resolve every effective candidate before DAG scheduling or any native fit.
    pub fn admit(&self, manifest: &super::N4mManifest, targets: &[String]) -> Result<(), String> {
        for (index, step) in self.steps.iter().enumerate() {
            let method = std::sync::Arc::new(
                manifest
                    .methods
                    .iter()
                    .find(|m| m.method_id == step.method_id)
                    .ok_or_else(|| format!("unknown native method {}", step.method_id))?
                    .clone(),
            );
            if (step.role == "augmenter") != step.augmentation_policy.is_some() {
                return Err("only augmenters require an explicit augmentation_policy".into());
            }
            if !method.roles.iter().any(|r| {
                if *r == super::N4mRole::Generic {
                    step.role == "procedure"
                } else {
                    r.as_str() == step.role
                }
            }) {
                return Err(format!(
                    "unsupported role {} for {}",
                    step.role, step.method_id
                ));
            }
            if method.capabilities.contains("retains_training_rows")
                && !step.allow_training_rows_in_artifact
            {
                return Err(format!(
                    "{} retains training rows; write `allow_training_rows_in_artifact: true` in its parameters to accept them in the model file",
                    step.method_id
                ));
            }
            let base = step.bound_params(targets)?;
            for candidate in self
                .candidates
                .iter()
                .take(if index + 1 == self.steps.len() {
                    self.candidates.len()
                } else {
                    1
                })
            {
                let mut params = base.clone();
                if index + 1 == self.steps.len() {
                    if candidate.contains_key("method_id")
                        || candidate.contains_key("unsafe_flags")
                        || candidate.contains_key("native_target_index")
                        || (!step.fit_inputs.is_empty()
                            && candidate.contains_key(super::METHODS_ESTIMATOR_FIT_INPUTS_PARAM))
                    {
                        return Err(
                            "candidate parameters cannot override method identity or safety".into(),
                        );
                    }
                    params.extend(candidate.clone());
                }
                let declared =
                    super::FitDeclarations::parse(&method, &params).map_err(|e| e.to_string())?;
                for target in [declared.y, declared.labels].into_iter().flatten() {
                    if targets.iter().filter(|n| **n == target.target).count() != 1 {
                        return Err(format!("unknown or ambiguous target {}", target.target));
                    }
                }
                let carrier = params
                    .remove(super::METHODS_ESTIMATOR_FIT_INPUTS_PARAM)
                    .unwrap_or_default();
                for key in ["native_target_index", "method_id", "unsafe_flags"] {
                    params.remove(key);
                }
                let resolved = method.resolve(&params).map_err(|e| e.to_string())?;
                for (key, usage) in &method.under(&resolved).inputs {
                    if usage != "required" || key == "x" {
                        continue;
                    }
                    let available = match key.as_str() {
                        "y" | "labels" => !targets.is_empty(),
                        "target_domain" => carrier
                            .get(key)
                            .or_else(|| carrier.get("X_target"))
                            .or_else(|| carrier.get("target_source"))
                            .or_else(|| carrier.get("target_partition"))
                            .is_some(),
                        // The source gives its wavelengths; the fit refuses one without them.
                        "axis" => true,
                        // Those of the dataset; the split refuses rows without them.
                        "groups" if step.role == "splitter" => true,
                        _ => carrier.get(key).is_some(),
                    };
                    if !available {
                        let how = match key.as_str() {
                            "target_domain" => {
                                ": give `target_source` or `target_partition` in its `fit_inputs`"
                            }
                            _ => "",
                        };
                        return Err(format!("{} requires fit input {key}{how}", step.method_id));
                    }
                }
            }
        }
        Ok(())
    }
}

/// IO-owned identities and declared folds for one selected training source.
///
/// The caller must supply the exact converted provider envelope and relations,
/// including any target-mask content identity. The caller retains IO task/role,
/// source and target-mask validation. Relation order is provider order;
/// target order is IO order. No feature or target buffers are carried here.
#[derive(Clone, Debug)]
pub struct NativeLinearPipelineFacts {
    pub envelope: ExternalDataPlanEnvelope,
    pub relations: SampleRelationSet,
    pub feature_set_id: String,
    pub source_id: String,
    pub target_names: Vec<String>,
    /// The training classes of each target, when the data names them with text: the
    /// class number is the position in the list. An empty list keeps the numbers.
    pub class_labels: Vec<Vec<String>>,
    /// The training rows in the caller's order, from the first
    /// `input_sample_ids` audit; `None` uses relation order. Declared fold
    /// indices and result rows are numbered by it.
    pub input_sample_ids: Option<Vec<String>>,
    /// IO-declared (train, validation) indices; retain their exact order.
    pub declared_folds: Vec<(Vec<i64>, Vec<i64>)>,
    /// One name per declared fold when the caller lists the folds. These folds
    /// may validate a row several times or never. Empty for IO-declared folds.
    pub declared_fold_ids: Vec<FoldId>,
}

/// Construct the existing fingerprint-bound linear training request.
///
/// `manifests` are the full catalog-derived manifests supplied by the host;
/// they are sorted by controller ID exactly as in the native Core caller.
/// Role-dependent classification/target-index policy, leakage, selection and
/// portable-refit checks are delegated to the unchanged request path below.
pub fn native_pipeline_training_request(
    facts: &NativeLinearPipelineFacts,
    recipe: &NativePipelineRecipe,
    manifests: &[ControllerManifest],
) -> Result<TrainingRequest, String> {
    let request = lower_native_pipeline(facts, recipe, manifests)?;
    validate_model_request(request, recipe)
}

pub(crate) fn validate_model_request(
    mut request: TrainingRequest,
    recipe: &NativePipelineRecipe,
) -> Result<TrainingRequest, String> {
    if !recipe.has_model() {
        return Err("export requires a terminal model".into());
    }
    request.request_fingerprint = request.compute_fingerprint().map_err(|e| e.to_string())?;
    request.validate().map_err(|e| e.to_string())?;
    let projected = request.project().map_err(|e| e.to_string())?;
    for (id, step) in request
        .graph
        .nodes
        .iter()
        .map(|n| n.id.as_str())
        .zip(recipe.graph_steps())
    {
        let node_id = NodeId::new(id).map_err(|e| e.to_string())?;
        let expected = format!("controller:n4m.{}", step.role);
        if projected
            .plan
            .node_plans
            .get(&node_id)
            .is_none_or(|node| node.controller_id.as_str() != expected)
        {
            return Err(format!(
                "native catalog role differs from declared role for {id}"
            ));
        }
    }
    if projected
        .plan
        .node_plans
        .values()
        .any(|node| !node.supported_phases.contains(&Phase::Refit))
    {
        return Err("every native pipeline step must support portable full refit".into());
    }
    Ok(request)
}

impl NativePipelineRecipe {
    pub(crate) fn splitter(&self) -> Option<&NativePipelineStep> {
        self.steps.first().filter(|s| s.role == "splitter")
    }
    pub(crate) fn procedure(&self) -> Option<&NativePipelineStep> {
        self.steps.last().filter(|s| s.role == "procedure")
    }
    pub(crate) fn graph_steps(&self) -> &[NativePipelineStep] {
        &self.steps[usize::from(self.splitter().is_some())
            ..self.steps.len() - usize::from(self.procedure().is_some())]
    }
    pub(crate) fn transformations_only(&self) -> bool {
        self.steps
            .iter()
            .all(|step| matches!(step.role.as_str(), "transformer" | "selector"))
    }
    pub(crate) fn has_model(&self) -> bool {
        self.steps
            .last()
            .is_some_and(|s| matches!(s.role.as_str(), "regressor" | "classifier"))
    }
}

/// Assemble the common IO binding and campaign before PLAN materializes a split.
/// Data-only operations execute this graph without a prediction contract.
pub(crate) fn lower_native_pipeline(
    facts: &NativeLinearPipelineFacts,
    recipe: &NativePipelineRecipe,
    manifests: &[ControllerManifest],
) -> Result<TrainingRequest, String> {
    lower_pipeline(facts, recipe, manifests, false)
}

/// [`lower_native_pipeline`]; `without_folds` asks for one fit on every row, whatever
/// their number and their groups.
pub(crate) fn lower_pipeline(
    facts: &NativeLinearPipelineFacts,
    recipe: &NativePipelineRecipe,
    manifests: &[ControllerManifest],
    without_folds: bool,
) -> Result<TrainingRequest, String> {
    if recipe.steps.is_empty()
        || recipe.steps.len() > 32
        || recipe.candidates.is_empty()
        || recipe.candidates.len() > 32
    {
        return Err(
            "native pipeline requires 1..32 steps and 1..32 candidate parameter maps".into(),
        );
    }
    let classification = recipe
        .steps
        .last()
        .is_some_and(|step| step.role == "classifier");
    if !recipe.has_model() && (recipe.candidates.len() != 1 || !recipe.candidates[0].is_empty()) {
        return Err("data operations require one fixed configuration".into());
    }
    let refit_only = without_folds
        || facts.target_names.is_empty()
        || (recipe.procedure().is_some()
            && recipe.splitter().is_none()
            && facts.declared_folds.is_empty());
    if facts.target_names.is_empty()
        && (recipe.has_model() || recipe.splitter().is_some() || !facts.declared_folds.is_empty())
    {
        return Err("target-bound PLAN, CV and models require a numeric target block".into());
    }
    let mut base = base_regression_training_request(
        RegressionData {
            envelope: &facts.envelope,
            relations: &facts.relations,
            feature_set_id: &facts.feature_set_id,
            source_id: &facts.source_id,
            target_names: &facts.target_names,
        },
        refit_only,
        json!({"n_components": 1}),
    )?;
    if let Some(step) = recipe.splitter() {
        if !facts.declared_folds.is_empty() {
            return Err("native splitter conflicts with declared folds".into());
        }
        let split = base.campaign.split_invocation.as_mut().unwrap();
        split.id = "native:split".into();
        split.controller_id = Some(
            dag_ml_core::ControllerId::new("controller:n4m.splitter").map_err(|e| e.to_string())?,
        );
        split.params = step.controller_params()?;
        split.fold_set = None;
    }
    if recipe.graph_steps().is_empty() {
        return Ok(base);
    }
    let mut manifests = manifests.to_vec();
    manifests.sort_by(|a, b| a.controller_id.cmp(&b.controller_id));
    let mut request = serde_json::to_value(base).map_err(|e| e.to_string())?;
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let mut ids = Vec::new();
    for (index, step) in recipe.graph_steps().iter().enumerate() {
        let final_step = recipe.has_model() && index + 1 == recipe.graph_steps().len();
        let kind = match (step.role.as_str(), final_step) {
            ("transformer" | "selector", false) => "transform",
            ("sample_filter", false) => "exclude",
            ("augmenter", false) => "augmentation",
            ("regressor" | "classifier", true) => "model",
            _ => return Err("invalid native role order: splitter first and model last".into()),
        };
        if step.method_id.trim().is_empty()
            || step.params.contains_key("method_id")
            || step.params.contains_key("unsafe_flags")
        {
            return Err(
                "method_id and unsafe_flags cannot be overridden by user parameters".into(),
            );
        }
        let id = if final_step {
            "model:pls".to_string()
        } else {
            format!("transform:{index}")
        };
        NodeId::new(&id).map_err(|e| e.to_string())?;
        let params = step.bound_params(&facts.target_names)?;
        nodes.push(json!({"id":id,"kind":kind,"operator":format!("n4m:{}",step.method_id),"params":params,
            "ports":{"inputs":[{"name":"x","kind":"data","representation":"tabular_numeric","cardinality":"one","description":""}],
            "outputs":[{"name":if final_step {"oof"} else {"x_out"},"kind":if final_step {"prediction"} else {"data"},"representation":if final_step {Value::Null} else {json!("tabular_numeric")},"cardinality":"one","description":""}]},"metadata":{},"seed_label":null}));
        if let Some(previous) = ids.last() {
            edges.push(json!({"source":{"node_id":previous,"port_name":"x_out"},"target":{"node_id":id,"port_name":"x"},
                "contract":{"kind":"data","representation":"tabular_numeric","requires_oof":false,"requires_fold_alignment":true,"propagates_lineage":true}}));
        }
        ids.push(id);
    }
    request["campaign"]["metadata"]["native_pipeline_target_names"] =
        request["options"]["outputs"][0]["target_names"].clone();
    if classification {
        request["options"]["outputs"][0]["class_labels"] = json!(facts.class_labels);
    }
    if let Some(index) = nodes
        .last()
        .and_then(|node| node["params"].get("native_target_index"))
    {
        let index = index
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .ok_or("native_target_index requires addressable nonnegative integer")?;
        for key in ["target_names", "target_units", "class_labels"] {
            let values = request["options"]["outputs"][0][key]
                .as_array()
                .ok_or("Invalid native output target schema")?;
            let value = values
                .get(index)
                .ok_or("native_target_index exceeds declared targets")?
                .clone();
            request["options"]["outputs"][0][key] = json!([value]);
        }
    }
    if classification {
        if request["options"]["outputs"][0]["target_names"]
            .as_array()
            .is_none_or(|names| names.len() != 1)
        {
            return Err("native classification requires exactly one target".into());
        }
        request["options"]["outputs"][0]["prediction_kind"] = json!("class_label");
        request["options"]["selection"]["id"] = json!("selection:balanced_accuracy");
        request["options"]["selection"]["metric"] =
            json!({"name":"balanced_accuracy","objective":"maximize"});
    }
    if !recipe.has_model() {
        request["graph"]["interface"]["outputs"] =
            nodes.last().unwrap()["ports"]["outputs"].clone();
    }
    request["graph"]["nodes"] = json!(nodes);
    request["graph"]["edges"] = json!(edges);
    request["controller_manifests"] = json!(manifests);
    // Only the first node reads raw IO buffers; subsequent nodes consume their
    // upstream native identity-keyed feature handles.
    let mut binding = request["campaign"]["data_bindings"]["model:pls"][0].clone();
    binding["node_id"] = json!(ids[0]);
    request["campaign"]["data_bindings"] = json!({ids[0].clone():[binding]});
    let shape = request["campaign"]["shape_plans"]["model:pls"].clone();
    let mut shapes = serde_json::Map::new();
    for (id, step) in ids.iter().zip(recipe.graph_steps()) {
        let mut declaration = shape.clone();
        declaration["node_id"] = json!(id);
        if let Some(policy) = &step.augmentation_policy {
            declaration["augmentation_policy"] = json!(policy);
        }
        shapes.insert(id.clone(), declaration);
    }
    request["campaign"]["shape_plans"] = Value::Object(shapes);
    let typed_binding: DataBinding =
        serde_json::from_value(request["campaign"]["data_bindings"][&ids[0]][0].clone())
            .map_err(|e| e.to_string())?;
    if !facts.target_names.is_empty() {
        request["data_identities"] =
            json!([
                TrainingDataIdentity::from_binding_envelope(&typed_binding, &facts.envelope)
                    .map_err(|e| e.to_string())?
            ]);
    }
    let input_sample_ids: Vec<String> = facts.input_sample_ids.clone().unwrap_or_else(|| {
        facts
            .relations
            .records
            .iter()
            .map(|r| r.sample_id.to_string())
            .collect()
    });
    let blocks = dependent_blocks(&facts.relations)?;
    let dependent = !blocks.is_empty();
    let trained: BTreeSet<_> = facts
        .relations
        .records
        .iter()
        .map(|r| r.sample_id.as_str())
        .collect();
    if !facts.declared_folds.is_empty() {
        let name = |i: usize| match facts.declared_fold_ids.get(i) {
            Some(id) => id.to_string(),
            None => format!("native.fold.{i}"),
        };
        let mut trains = facts.declared_folds.iter().map(|(train, _)| train);
        if let Some(i) = trains.position(Vec::is_empty) {
            return Err(format!("declared fold `{}` has no training rows", name(i)));
        }
        let sample_ids: Vec<_> = input_sample_ids
            .iter()
            .filter(|id| trained.contains(id.as_str()))
            .cloned()
            .collect();
        let mut fold_set = json!({"id":"native:declared-folds","sample_ids":sample_ids,"sample_groups":{},
            "folds":facts.declared_folds.iter().enumerate().map(|(i,(train,validation))|{
                let select = |indexes:&Vec<i64>| -> Result<Vec<String>,String> {
                    indexes.iter().map(|index| usize::try_from(*index).ok().and_then(|position|sample_ids.get(position)).cloned().ok_or("declared fold index outside native training cohort".into())).collect()
                };
                Ok(json!({"fold_id":name(i),"train_sample_ids":select(train)?,"validation_sample_ids":select(validation)?,"metadata":{}}))
            }).collect::<Result<Vec<_>,String>>()?});
        let mut folds: FoldSet =
            serde_json::from_value(fold_set.clone()).map_err(|e| e.to_string())?;
        if !facts.declared_fold_ids.is_empty() && folds.validate().is_err() {
            folds.partition_mode = FoldPartitionMode::Resampled;
            fold_set["partition_mode"] = json!(folds.partition_mode);
        }
        if dependent {
            let policy = LeakageUnitPolicy {
                split_unit: SplitUnit::Group,
                ..Default::default()
            };
            // DAG-ML refuses folds that separate a block when it admits them.
            // They keep the declared groups, so that it names the relation.
            fold_set["sample_groups"] =
                if admit_fold_set(&folds, Some(&facts.relations), &[&policy]).is_ok() {
                    json!(blocks)
                } else {
                    facts
                        .relations
                        .records
                        .iter()
                        .map(|r| {
                            let group = r.group_id.as_ref().map(|g| g.as_str());
                            let sample = r.sample_id.as_str();
                            (sample.to_owned(), json!(group.unwrap_or(sample)))
                        })
                        .collect::<serde_json::Map<_, _>>()
                        .into()
                };
        }
        request["campaign"]["split_invocation"]["fold_set"] = fold_set;
        request["campaign"]["split_invocation"]["id"] = json!("native:declared-folds");
    }
    if !refit_only && dependent {
        request["campaign"]["leakage_policy"]["split_unit"] = json!("group");
        request["campaign"]["leakage_policy"]["require_group_ids"] = json!(true);
        request["campaign"]["split_invocation"]["leakage_policy"] =
            request["campaign"]["leakage_policy"].clone();
    }
    request["campaign"]["metadata"]["native_pipeline_recipe"] = json!(recipe);
    // Result rows are numbered by this order, so it must be the caller's.
    request["campaign"]["metadata"]["input_sample_ids"] = json!(input_sample_ids);
    for candidate in &recipe.candidates {
        if candidate.contains_key("method_id")
            || candidate.contains_key("unsafe_flags")
            || candidate.contains_key("native_target_index")
        {
            return Err("candidate parameters cannot override method identity or safety".into());
        }
    }
    request["campaign"]["generation"] = json!({"strategy":"cartesian","max_variants":recipe.candidates.len(),
        "dimensions":[{"name":"native_model_params","choices":recipe.candidates.iter().enumerate().map(|(i,params)|json!({
            "label":format!("candidate_{i}"),"value":i,"param_overrides":if params.is_empty() {vec![]} else {vec![json!({"node_id":"model:pls","params":params})]},"active_subsequence":null})).collect::<Vec<_>>()}]});
    let request: TrainingRequest = serde_json::from_value(request).map_err(|e| e.to_string())?;
    Ok(request)
}

/// Shared inputs borrowed from a native request or an IO package provider.
pub(crate) struct RegressionData<'a> {
    pub envelope: &'a ExternalDataPlanEnvelope,
    pub relations: &'a SampleRelationSet,
    pub feature_set_id: &'a str,
    pub source_id: &'a str,
    pub target_names: &'a [String],
}

/// The samples that a group, a unit or an origin joins, which stay on one side of a fold. Empty
/// when each sample is alone.
fn dependent_blocks(
    relations: &SampleRelationSet,
) -> Result<BTreeMap<dag_ml_core::SampleId, dag_ml_core::GroupId>, String> {
    let blocks = relations.split_blocks().map_err(|e| e.to_string())?;
    let alone = blocks.values().collect::<BTreeSet<_>>().len() == blocks.len();
    Ok(if alone { BTreeMap::new() } else { blocks })
}

/// DAG-ML owns the assignment. Core retains its published fold identifiers. The samples of one
/// block stay in one fold.
pub(crate) fn canonical_folds(
    sample_ids: &[dag_ml_core::SampleId],
    blocks: &BTreeMap<dag_ml_core::SampleId, dag_ml_core::GroupId>,
) -> Result<dag_ml_core::FoldSet, String> {
    let mut split = dag_ml_core::KFoldSpec {
        n_splits: 2,
        shuffle: false,
        seed: None,
    }
    .split_blocks_in_input_order("core:canonical:two-fold", sample_ids, blocks)
    .map_err(|error| error.to_string())?;
    for (index, fold) in split.folds.iter_mut().enumerate() {
        fold.fold_id = dag_ml_core::FoldId::new(format!("core.fold.{index}"))
            .map_err(|error| error.to_string())?;
    }
    Ok(split)
}

pub(crate) fn base_regression_training_request(
    facts: RegressionData<'_>,
    refit_only: bool,
    node_params: Value,
) -> Result<TrainingRequest, String> {
    let mut sample_ids = Vec::new();
    let mut seen = BTreeSet::new();
    for relation in &facts.relations.records {
        let partitions: Vec<_> = relation
            .tags
            .iter()
            .filter(|tag| tag.starts_with("partition:"))
            .collect();
        if partitions.len() != 1 || partitions[0] != "partition:train" {
            return Err("canonical PLS training requires only train partition rows".into());
        }
        if relation.is_augmented || relation.excluded {
            return Err(
                "canonical PLS requires unaugmented, included, origin-free samples".to_string(),
            );
        }
        let sample_id = &relation.sample_id;
        if !seen.insert(sample_id) {
            return Err(format!(
                "canonical PLS requires one relation per sample; `{sample_id}` is duplicated"
            ));
        }
        sample_ids.push(sample_id.clone());
    }
    if !refit_only && sample_ids.len() < 4 {
        return Err(format!(
            "canonical PLS requires at least four samples, got {}",
            sample_ids.len()
        ));
    }
    let envelope = facts.envelope;
    let relation_fingerprint = envelope
        .relation_fingerprint
        .clone()
        .ok_or("canonical PLS requires a relation fingerprint")?;
    let binding: DataBinding = serde_json::from_value(serde_json::json!({
        "node_id": "model:pls",
        "input_name": "x",
        "request_id": "io:canonical-raw-pls",
        "schema_fingerprint": envelope.schema_fingerprint,
        "plan_fingerprint": envelope.plan_fingerprint,
        "relation_fingerprint": relation_fingerprint,
        "output_representation": "tabular_numeric",
        "feature_set_id": facts.feature_set_id,
        "source_ids": [facts.source_id],
        "require_relations": true,
        "view_policy": {
            "fit_partition": "fold_train",
            "predict_partition": "fold_validation",
            "include_augmented_train": false,
            "include_augmented_validation": false,
            "include_excluded": false,
            "require_sample_ids": true
        },
        "metadata": {}
    }))
    .map_err(|error| error.to_string())?;
    let data_identities = if facts.target_names.is_empty() {
        Vec::new()
    } else {
        vec![
            TrainingDataIdentity::from_binding_envelope(&binding, envelope)
                .map_err(|e| e.to_string())?,
        ]
    };
    let graph: GraphSpec = serde_json::from_value(serde_json::json!({
        "id": "core-canonical-raw-pls",
        "interface": {
            "inputs": [{"name": "x", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": "selected IO numeric source"}],
            "outputs": [{"name": "prediction", "kind": "prediction", "representation": null, "cardinality": "one", "description": "PLS prediction"}]
        },
        "nodes": [{
            "id": "model:pls",
            "kind": "model",
            "operator": "pls",
            "params": node_params,
            "ports": {
                "inputs": [{"name": "x", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": ""}],
                "outputs": [{"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}]
            },
            "metadata": {},
            "seed_label": null
        }],
        "edges": [],
        "search_space_fingerprint": null,
        "metadata": {}
    }))
    .map_err(|error| error.to_string())?;
    let leakage = json!({
        "split_unit": "sample",
        "forbid_origin_cross_fold": true,
        "allow_observation_split_with_shared_target": false,
        "require_group_ids": false,
        "unsafe_flags": []
    });
    let split_invocation = if refit_only {
        Value::Null
    } else {
        let blocks = dependent_blocks(facts.relations)?;
        let folds = canonical_folds(&sample_ids, &blocks)?;
        json!({
            "id": folds.id,
            "controller_id": null,
            "leakage_policy": leakage,
            "params": {"kind": "precomputed"},
            "fold_set": folds
        })
    };
    let campaign = serde_json::from_value(serde_json::json!({
        "id": "campaign:core:canonical-raw-pls",
        "root_seed": 91,
        "leakage_policy": leakage,
        "aggregation_policy": {
            "aggregation_level": "sample",
            "method": "mean",
            "weights": "none",
            "emit_parallel_metrics": true,
            "selection_metric_level": "sample",
            "store_raw_predictions": true,
            "store_aggregated_predictions": true
        },
        "split_invocation": split_invocation,
        "generation": {"strategy": "none", "dimensions": [], "max_variants": 1},
        "shape_plans": {
            "model:pls": {
                "node_id": "model:pls",
                "input_granularity": "sample",
                "target_granularity": "sample",
                "fit_rows": "fold_train",
                "predict_rows": "fold_validation",
                "feature_namespace": facts.source_id,
                "feature_schema_fingerprint": null,
                "target_space": "raw",
                "aggregation_policy": {
                    "aggregation_level": "sample", "method": "mean", "weights": "none",
                    "emit_parallel_metrics": true, "selection_metric_level": "sample",
                    "store_raw_predictions": true, "store_aggregated_predictions": true
                },
                "augmentation_policy": {
                    "sample_scope": "train_only", "feature_scope": "train_only",
                    "require_origin_id": true, "inherit_group": true, "inherit_target": true
                },
                "selection_policy": {"scope": "none", "store_masks": true, "allow_schema_mismatch_on_join": false}
            }
        },
        "data_bindings": {"model:pls": [binding]},
        "metadata": {}
    }))
    .map_err(|error| error.to_string())?;
    let controller_manifests = serde_json::from_value(serde_json::json!([{
        "controller_id": "controller:methods.pls",
        "controller_version": "libn4m-2.5",
        "operator_kind": "model",
        "priority": 0,
        "supported_phases": ["FIT_CV", "REFIT", "PREDICT"],
        "input_ports": [{"name": "x", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": ""}],
        "output_ports": [{"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}],
        "data_requirements": null,
        "capabilities": ["deterministic", "thread_safe", "process_safe", "emits_predictions", "emits_artifacts", "stateful", "supports_portable_full_refit"],
        "fit_scope": "fold_train",
        "rng_policy": "uses_core_seed",
        "artifact_policy": "serializable"
    }]))
    .map_err(|error| error.to_string())?;
    let target_names = facts.target_names;
    let target_units = vec![None::<String>; target_names.len()];
    let class_labels = vec![Vec::<String>::new(); target_names.len()];
    let options = serde_json::from_value(serde_json::json!({
        "refit": true,
        "refit_strategy": "refit_one",
        "seed": 91,
        "selection": {
            "id": "selection:rmse",
            "metric": {"name": "rmse", "objective": "minimize"},
            "required_metric_level": "sample",
            "require_finite": true,
            "evaluation_scope": "oof"
        },
        "selection_output_id": "output:prediction",
        "outputs": [{
            "output_id": "output:prediction", "node_id": "model:pls", "port_name": "oof",
            "prediction_level": "sample", "unit_level": "physical_sample",
            "prediction_kind": "regression_point", "target_names": target_names,
            "target_units": target_units, "class_labels": class_labels,
            "output_order": "target_order", "target_space": "raw"
        }],
        "scheduler": {"kind": "sequential", "backend": null, "workers": 1},
        "resources": {"cpu_threads": 1, "memory_bytes": null, "gpu_devices": [], "wall_time_ms": null},
        "artifacts": {"cv_artifacts": "discard", "prediction_caches": "retain", "fitted_artifacts": "portable_required"}
    }))
    .map_err(|error| error.to_string())?;
    let request = TrainingRequest {
        schema_version: TRAINING_REQUEST_SCHEMA_VERSION,
        request_id: "training:core:canonical-raw-pls".into(),
        plan_id: "plan:core:canonical-raw-pls".into(),
        graph,
        campaign,
        controller_manifests,
        data_identities,
        parameter_patches: vec![],
        patch_policies: vec![],
        influence_requirements: vec![],
        training_losses: vec![],
        options,
        request_fingerprint: "0".repeat(64),
    };

    Ok(request)
}

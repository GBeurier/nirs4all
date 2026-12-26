//! Single-source, prediction-only Ridge stacks. DAG-ML owns both levels of
//! cross-fitting and the PredictionStore. Only the base nodes see features.
use super::*;
use dag_ml_core::{
    controller_adapter::HostControllerSpec, ControllerCapability, NodeKind, TrainingDataIdentity,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum StackKind {
    #[serde(rename = "aom_pop.linear_ridge_stack")]
    LinearRidge,
    #[serde(rename = "models.ensembles.moment_stack")]
    Moment,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StackRecipe {
    pub method_id: StackKind,
    pub bases: Vec<NativePipelineStep>,
    pub inner_folds: usize,
    pub ridge_lambda: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    dataset: Value,
    stack: StackRecipe,
    operands: Option<crate::methods::MethodsDatasetOperands>,
    /// Read by `run_options`.
    #[serde(rename = "n_jobs")]
    _n_jobs: Option<serde::de::IgnoredAny>,
    #[serde(rename = "checkpoint")]
    _checkpoint: Option<serde::de::IgnoredAny>,
}

impl StackRecipe {
    fn request(
        &mut self,
        facts: &crate::methods_contracts::NativeLinearPipelineFacts,
        library: &Path,
    ) -> Result<TrainingRequest, String> {
        if self.bases.len() < 2
            || self.inner_folds < 2
            || !self.ridge_lambda.is_finite()
            || self.ridge_lambda < 0.
            || facts.target_names.len() != 1
        {
            return Err("a stack requires two or more bases and folds, one response and a nonnegative Ridge penalty".into());
        }
        if facts.declared_folds.len() == 1 {
            return Err("a stack needs at least two folds: its final model learns from the out-of-fold predictions of every row".into());
        }
        let mut recipe = NativePipelineRecipe {
            steps: self.bases.clone(),
            candidates: vec![BTreeMap::new()],
        };
        let mut manifests = native_controller_manifests(library, &mut recipe, &facts.target_names)?;
        // Bases, the signed metadata and the echoed config carry the
        // Methods-typed parameters from here on.
        self.bases = recipe.steps;
        let version = manifests
            .iter()
            .find(|m| m.controller_id.as_str() == "controller:n4m.regressor")
            .ok_or("missing native regression role")?
            .controller_version
            .clone();
        let id = crate::methods::METHODS_RIDGE_CONTROLLER_ID;
        let mut spec = HostControllerSpec::new(id, version, NodeKind::Model);
        spec.added_capabilities.extend([
            ControllerCapability::ConsumesOofPredictions,
            ControllerCapability::SupportsPortableFullRefit,
        ]);
        let mut inputs = Vec::new();
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let first = NativePipelineRecipe {
            steps: vec![self.bases[0].clone()],
            candidates: recipe.candidates.clone(),
        };
        let mut request =
            crate::methods_contracts::lower_native_pipeline(facts, &first, &manifests)?;
        #[cfg(target_arch = "wasm32")]
        crate::bridge::browser_options(&mut request, facts.declared_folds.is_empty())?;
        let old = &request.graph.nodes[0];
        let meta = "model:ridge";
        for (i, step) in self.bases.iter().enumerate() {
            if step.role != "regressor" || step.params.contains_key("native_target_index") {
                return Err("stack bases must be single-response regressors".into());
            }
            // These are recipe constraints. All numerical parameters and
            // model state still go through the ordinary manifest role.
            let eligible = match step.method_id.as_str() {
                "aom_pop.aom_chain_sweep" => {
                    step.fit_inputs.contains_key("fold_ids")
                        && (matches!(self.method_id, StackKind::Moment)
                            || step.params.get("heads").is_none_or(|v| v == "ridge"))
                }
                "models.regularized.ridge" => true,
                "models.pls.pls_regression"
                | "models.pls.cppls"
                | "models.pls.pcr"
                | "models.regularized.continuum_regression"
                | "models.specialized.ecr" => matches!(self.method_id, StackKind::Moment),
                _ => false,
            };
            if !eligible {
                return Err("incompatible stack base or missing sweep fold_ids".into());
            }
            let base = format!("model:base:{i:020}");
            let port = format!("oof_{i}");
            let mut node = json!(old);
            node["id"] = json!(base);
            node["operator"] = json!(format!("n4m:{}", step.method_id));
            node["params"] = json!(step.bound_params(&facts.target_names)?);
            nodes.push(node);
            inputs.push(json!({"name":port,"kind":"prediction","representation":null,"cardinality":"one","description":""}));
            edges.push(json!({"source":{"node_id":base,"port_name":"oof"},"target":{"node_id":meta,"port_name":port},
                "contract":{"kind":"prediction","representation":null,"requires_oof":true,"requires_fold_alignment":true,"propagates_lineage":true}}));
        }
        inputs.push(json!({"name":"x_original","kind":"data","representation":"tabular_numeric","cardinality":"one","description":""}));
        spec.input_ports = Some(serde_json::from_value(json!(inputs)).map_err(|e| e.to_string())?);
        manifests.push(spec.derive().map_err(|e| e.to_string())?);
        manifests.sort_by(|a, b| a.controller_id.cmp(&b.controller_id));
        request.controller_manifests = manifests;
        let group = request.campaign.leakage_policy.require_group_ids;
        let inner = if group {
            json!({"kind":"group_kfold","n_splits":self.inner_folds})
        } else {
            json!({"kind":"kfold","n_splits":self.inner_folds,"shuffle":false,"seed":91})
        };
        nodes.push(json!({"id":meta,"kind":"model","operator":"ridge_meta","params":{"ridge_lambda":self.ridge_lambda},
            "ports":{"inputs":inputs,"outputs":old.ports.outputs},
            "metadata":{"dsl_inner_cv":inner,"controller_id":id,"stacking_oof_execution":"nested_oof_v1","stacking_refit_oof":"partitioned_inner_v1"},
            "seed_label":null}));
        let campaign = &mut request.campaign;
        let binding = campaign.data_bindings.remove(&old.id).unwrap().remove(0);
        let shape = campaign.shape_plans.remove(&old.id).unwrap();
        request.graph.nodes = serde_json::from_value(json!(nodes)).map_err(|e| e.to_string())?;
        request.graph.edges = serde_json::from_value(json!(edges)).map_err(|e| e.to_string())?;
        request.data_identities.clear();
        for node in &request.graph.nodes {
            let mut data = binding.clone();
            data.node_id = node.id.clone();
            if node.id.as_str() == meta {
                data.input_name = "x_original".into()
            }
            let mut plan = shape.clone();
            plan.node_id = node.id.clone();
            request.data_identities.push(
                TrainingDataIdentity::from_binding_envelope(&data, &facts.envelope)
                    .map_err(|e| e.to_string())?,
            );
            campaign.data_bindings.insert(node.id.clone(), vec![data]);
            campaign.shape_plans.insert(node.id.clone(), plan);
        }
        campaign.metadata.remove("native_pipeline_recipe");
        campaign
            .metadata
            .insert("native_stack_recipe".into(), json!(self));
        request.options.outputs[0].node_id = request.graph.nodes.last().unwrap().id.clone();
        #[cfg(target_arch = "wasm32")]
        crate::bridge::browser_options(&mut request, facts.declared_folds.is_empty())?;
        request.request_fingerprint = request.compute_fingerprint().map_err(|e| e.to_string())?;
        request.validate().map_err(|e| e.to_string())?;
        Ok(request)
    }
}

/// Train a stack and retain the full DAG outcome, including the actual
/// refitted base states and Ridge state in its portable package.
pub fn run_stack(
    record: &Value,
    source_id: &str,
    library: &Path,
    run_id: &str,
) -> Result<Value, String> {
    let mut input: Input =
        serde::Deserialize::deserialize(record).map_err(|e: serde_json::Error| e.to_string())?;
    let unused = match &input.operands {
        Some(supplied) => NativePipelineRecipe {
            steps: input.stack.bases.clone(),
            candidates: Vec::new(),
        }
        .unused_operands(supplied)?,
        None => Vec::new(),
    };
    let (dataset, _) =
        nirs4all_io_core::public_dataset::masked_matrix_dataset_package(&input.dataset, source_id)?;
    let provider = DatasetPackageMethodsProvider::for_operation(
        &dataset,
        source_id,
        Some(false),
        true,
        input.operands,
    )?
    .refuse_copies()?
    .with_unused_operands(&unused);
    let facts = crate::n4a_owner_portable::provider_linear_facts(&dataset, &provider)?;
    dsl_units::weigh_recipe(library, &provider, &mut input.stack.bases)?;
    let mut request = input.stack.request(&facts, library)?;
    dsl_units::count_once(&mut request, &provider)?;
    request.request_fingerprint = request.compute_fingerprint().map_err(|e| e.to_string())?;
    let (training, package) = execute_provider_training(&provider, library, run_id, &request)?;
    Ok(crate::run_states::trained_record(
        "nirs4all.native-stack.v1",
        json!({"stack": input.stack, "source_id": source_id}),
        &training,
        Some(&package),
    ))
}

/// Export an eligible stack as a single native predictor. Prediction through
/// the original graph remains available and keeps its exact operation order.
#[cfg(not(target_arch = "wasm32"))]
pub fn export_stack_affine(record: &Value, library: &Path) -> Result<Vec<u8>, String> {
    let package = validate_pipeline(record)?;
    let stack: StackRecipe =
        serde_json::from_value(record["config"]["stack"].clone()).map_err(|e| e.to_string())?;
    crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    compress(&stack, &package).map_err(|e| e.to_string())
}

#[cfg(not(target_arch = "wasm32"))]
fn compress(
    stack: &StackRecipe,
    package: &PortablePredictorPackage,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    use n4m::{
        roles::{self, FitInputs, ParamValue, Params, RolePipeline},
        Context, MatrixRef, Model,
    };
    let bundle = &package.execution_bundle;
    let payload = |node: &str| {
        let artifact = bundle
            .refit_artifacts
            .iter()
            .find(|r| r.node_id.as_str() == node)
            .ok_or("missing stack refit")?;
        bundle
            .raw_artifact_payloads
            .get(&artifact.artifact.id)
            .ok_or("missing native state")
    };
    let ctx = Context::new()?;
    let meta = payload("model:ridge")?;
    let samples = usize::try_from(n4m::inspect_n4mm(meta)?.training_samples)?;
    let (weights, bias) = Model::import_n4mm(&ctx, meta)?.coefficient_arrays(&ctx)?;
    let n = stack.bases.len();
    let mut columns = Vec::new();
    let mut intercepts = Vec::new();
    for (i, step) in stack.bases.iter().enumerate() {
        let method = &step.method_id;
        let params = crate::n4m_roles::n4m_params(
            &ctx,
            &roles::method_info(method)?,
            &step.params.clone().into_iter().collect(),
        )?;
        let mut pipeline = RolePipeline::new(&ctx, &[(method, Some(&params))])?;
        pipeline.import_states(&ctx, &[payload(&format!("model:base:{i:020}"))?])?;
        let (coef, intercept) = pipeline.input_affine_coefficients(&ctx)?;
        if coef.cols != 1
            || columns
                .first()
                .is_some_and(|c: &Vec<f64>| c.len() != coef.rows)
        {
            return Err("stack needs scalar affine bases of equal width".into());
        }
        columns.push(coef.data);
        intercepts.extend(intercept);
    }
    let width = columns.first().ok_or("missing stack bases")?.len();
    let features = (0..width)
        .flat_map(|i| columns.iter().map(move |col| col[i]))
        .collect::<Vec<_>>();
    let id = "aom_pop.linear_stack_compress";
    let mut params = Params::new(&ctx, id)?;
    for (name, values) in [
        ("base_intercepts", intercepts),
        ("meta_weights", weights.data),
        ("meta_intercept", bias.data),
    ] {
        params.set(name, &ParamValue::DoubleArray(values))?;
    }
    let fit = FitInputs::new(MatrixRef::row_major(&features, width, n)?);
    let r = roles::run_procedure(&ctx, id, Some(&params), &fit)?;
    Ok(Model::import_linear_predictor(
        &ctx,
        samples,
        width,
        1,
        &r.double_matrix("coefficients")?.data,
        &r.double_matrix("intercept")?.data,
    )?
    .export_n4mm()?)
}

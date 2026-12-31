use crate::methods::{contracts::*, MethodsRuntime};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
pub fn inspect_methods_native_predictor_descriptor_v1(
    artifact: &dag_ml_core::ArtifactRef,
    payload: &[u8],
) -> dag_ml_core::Result<dag_ml_core::NativePredictorDescriptorV1> {
    validate_methods_artifact(artifact)?;
    if artifact.kind != "n4m_model" {
        return Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
            "artifact `{}` does not match its native predictor descriptor",
            artifact.id
        )));
    }
    inspect_methods_native_predictor_bytes_v1(&artifact.controller_id, payload)
}
#[derive(Clone, Debug, Eq, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct MethodsPlsPipelineParamsV1 {
    schema_version: u32,
    pipeline_type: String,
    savgol_window: i32,
    savgol_poly_degree: i32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct MethodsPlsParams {
    n_components: i32,
    pipeline: Option<MethodsPlsPipelineParamsV1>,
}

fn methods_pls_params(
    params: &BTreeMap<String, serde_json::Value>,
) -> dag_ml_core::Result<MethodsPlsParams> {
    let pipeline_shape =
        params.contains_key("pipeline") && params.len() == 2 && params.contains_key("n_components");
    let raw_shape = !params.contains_key("pipeline")
        && params.len() == 1
        && params.contains_key("n_components");
    let legacy_sklearn_shape = !params.contains_key("pipeline")
        && params.len() == 5
        && ["copy", "max_iter", "n_components", "scale", "tol"]
            .iter()
            .all(|key| params.contains_key(*key));
    if !pipeline_shape && !raw_shape && !legacy_sklearn_shape {
        return Err(dag_ml_core::DagMlError::RuntimeValidation(
            "portable Methods PLS accepts only `n_components`, the exact historical sklearn PLS defaults, or the optional exact `pipeline` block".to_string(),
        ));
    }
    if legacy_sklearn_shape
        && (params["copy"].as_bool() != Some(true)
            || params["max_iter"].as_i64() != Some(500)
            || params["scale"].as_bool() != Some(true)
            || params["tol"].as_f64() != Some(1.0e-6))
    {
        return Err(dag_ml_core::DagMlError::RuntimeValidation(
            "portable Methods PLS historical sklearn parameters must keep canonical defaults `copy=true`, `max_iter=500`, `scale=true`, and `tol=1e-6`".to_string(),
        ));
    }
    let n_components = params["n_components"]
        .as_i64()
        .and_then(|value| i32::try_from(value).ok())
        .filter(|value| *value > 0)
        .ok_or_else(|| {
            dag_ml_core::DagMlError::RuntimeValidation(
                "portable Methods PLS `n_components` must be a positive i32".to_string(),
            )
        })?;
    let pipeline = params
        .get("pipeline")
        .map(|value| {
            serde_json::from_value::<MethodsPlsPipelineParamsV1>(value.clone()).map_err(|error| {
                dag_ml_core::DagMlError::RuntimeValidation(format!(
                    "portable Methods PLS pipeline block is invalid: {error}"
                ))
            })
        })
        .transpose()?;
    if let Some(pipeline) = &pipeline {
        if pipeline.schema_version != 1
            || pipeline.pipeline_type != NATIVE_PREDICTOR_PIPELINE_TYPE_SNV_SAVGOL_V1
        {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "portable Methods PLS supports only the SNV -> Savitzky-Golay smooth pipeline v1"
                    .to_string(),
            ));
        }
        if !(3..=501).contains(&pipeline.savgol_window)
            || pipeline.savgol_window % 2 == 0
            || pipeline.savgol_poly_degree < 0
            || pipeline.savgol_poly_degree >= pipeline.savgol_window
        {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "portable Methods PLS pipeline has invalid Savitzky-Golay parameters".to_string(),
            ));
        }
    }
    Ok(MethodsPlsParams {
        n_components,
        pipeline,
    })
}

pub(super) fn validate_methods_pls_descriptor_against_params(
    params: &BTreeMap<String, serde_json::Value>,
    descriptor: Option<&dag_ml_core::runtime::NativePredictorDescriptorV1>,
) -> dag_ml_core::Result<()> {
    let params = methods_pls_params(params)?;
    let descriptor_pipeline = descriptor.and_then(|value| value.pipeline.as_ref());
    let matches_pipeline = match (&params.pipeline, descriptor_pipeline) {
        (None, None) => true,
        (Some(expected), Some(actual)) => {
            actual.pipeline_type == expected.pipeline_type
                && actual.savgol_window == expected.savgol_window
                && actual.savgol_poly_degree == expected.savgol_poly_degree
        }
        _ => false,
    };
    if !matches_pipeline
        || descriptor.is_some_and(|value| value.dimensions.n_components != params.n_components)
    {
        return Err(dag_ml_core::DagMlError::RuntimeValidation(
            "portable Methods PLS parameters do not match the native predictor descriptor"
                .to_string(),
        ));
    }
    Ok(())
}

/// Inspect complete N4MM bytes and derive their product-safe descriptor V1.
///
/// This is the public attestation route for new publications and historical
/// Archive V2 members that predate an embedded descriptor. The result comes
/// only from Methods' native `n4m_serialization_inspect_model_v1` contract;
/// callers cannot supply JSON metadata or capability claims. Controller,
/// storage algorithm, required capabilities and controller-specific
/// dimensions are checked before a descriptor is returned.
#[cfg(not(target_arch = "wasm32"))]
pub fn inspect_methods_native_predictor_bytes_v1(
    owner_controller: &dag_ml_core::ControllerId,
    payload: &[u8],
) -> dag_ml_core::Result<dag_ml_core::runtime::NativePredictorDescriptorV1> {
    use dag_ml_core::runtime::{
        NativePredictorDescriptorV1, NativePredictorDimensionsV1, NativePredictorPipelineV1,
        NativePredictorWriterAbiV1, NATIVE_PREDICTOR_DESCRIPTOR_SCHEMA_VERSION_V1,
        NATIVE_PREDICTOR_DESCRIPTOR_TYPE_V1, NATIVE_PREDICTOR_PIPELINE_FINGERPRINT_FNV1A64_V1,
    };

    let info = n4m::inspect_n4mm(payload).map_err(|error| {
        dag_ml_core::DagMlError::RuntimeValidation(format!(
            "native Methods predictor inspection failed: {error}"
        ))
    })?;
    let pipeline = info.pipeline.map(|pipeline| NativePredictorPipelineV1 {
        pipeline_type: NATIVE_PREDICTOR_PIPELINE_TYPE_SNV_SAVGOL_V1.to_string(),
        schema_version: pipeline.schema_version,
        operator_count: pipeline.operator_count,
        raw_n_features: pipeline.raw_n_features,
        model_n_features: pipeline.model_n_features,
        fingerprint_algorithm: NATIVE_PREDICTOR_PIPELINE_FINGERPRINT_FNV1A64_V1.to_string(),
        native_fingerprint: format!("{:016x}", pipeline.fingerprint),
        savgol_window: pipeline.savgol_window,
        savgol_poly_degree: pipeline.savgol_poly_degree,
    });
    let mut descriptor = NativePredictorDescriptorV1 {
        descriptor_type: NATIVE_PREDICTOR_DESCRIPTOR_TYPE_V1.to_string(),
        schema_version: NATIVE_PREDICTOR_DESCRIPTOR_SCHEMA_VERSION_V1,
        artifact_sha256: format!("{:x}", Sha256::digest(payload)),
        owner_controller: owner_controller.clone(),
        format: NATIVE_PREDICTOR_FORMAT_N4MM.to_string(),
        format_version: info.format_version,
        writer_abi: NativePredictorWriterAbiV1 {
            major: info.writer_abi.0,
            minor: info.writer_abi.1,
            patch: info.writer_abi.2,
        },
        storage_algorithm: info.algorithm,
        capabilities: info.capabilities,
        dimensions: NativePredictorDimensionsV1 {
            training_samples: info.training_samples,
            n_features: info.n_features,
            n_targets: info.n_targets,
            n_components: info.n_components,
        },
        pipeline,
        descriptor_fingerprint: String::new(),
    };
    descriptor.descriptor_fingerprint = descriptor.compute_fingerprint()?;
    descriptor.validate()?;
    validate_methods_predictor_descriptor(&descriptor)?;
    Ok(descriptor)
}

#[cfg(target_arch = "wasm32")]
use crate::bridge::inspect_methods_native_predictor_bytes_v1;
mod pls_controller {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;

    use super::super::{estimator::call_error, residual::refuse_residual_targets};
    use super::*;
    use dag_ml_core::runtime::{
        dense_stacking_matrix, stacking_deliveries, ArtifactBackend, ArtifactRef, HandleKind,
        HandleRef, LineageRecord, NodeResult, NodeTask, NumericViewData, NumericViewRequest,
        RuntimeController, RuntimeDataProvider, StackingDelivery,
    };
    use dag_ml_core::{
        ArtifactId, ControllerId, DagMlError, LineageId, Phase, PredictionBlock, PredictionLevel,
        PredictionPartition, PredictionUnitId, RegressionTargetBlock, Result, StateBytes,
    };
    use n4m::{Config, Context, MatrixRef, Model};

    /// Execution-local native PLS controller.  It creates and drops `Context`,
    /// `Config`, and `Model` inside each invocation; the only retained state is
    /// exported N4MM bytes keyed by their durable artifact identity until the
    /// scheduler transfers them into the execution bundle.
    pub struct MethodsPlsController {
        id: ControllerId,
        runtime: MethodsRuntime,
        next_handle: AtomicU64,
        /// Refit export is a one-shot transfer into the bundle.  It is never
        /// consulted by replay and is removed immediately by the scheduler.
        exported_n4mm_by_artifact: Mutex<BTreeMap<ArtifactId, StateBytes>>,
        /// Replay hydration creates fresh process-local handles from durable
        /// bundle bytes.  These entries are keyed by invocation-local handle,
        /// not an artifact id or a prior-controller handle map.
        hydrated_n4mm_by_handle: Mutex<BTreeMap<u64, StateBytes>>,
    }

    impl MethodsPlsController {
        pub fn new(runtime: MethodsRuntime) -> Self {
            Self {
                id: ControllerId::new(METHODS_PLS_CONTROLLER_ID)
                    .expect("Methods PLS controller id is valid"),
                runtime,
                next_handle: AtomicU64::new(0),
                exported_n4mm_by_artifact: Mutex::new(BTreeMap::new()),
                hydrated_n4mm_by_handle: Mutex::new(BTreeMap::new()),
            }
        }

        /// Test-harness diagnostic for invocation-local payload ownership.
        #[doc(hidden)]
        pub fn hydrated_payload_count(&self) -> Result<usize> {
            self.hydrated_n4mm_by_handle
                .lock()
                .map(|payloads| payloads.len())
                .map_err(|_| {
                    DagMlError::RuntimeValidation(
                        "portable Methods PLS hydrated N4MM lock poisoned".to_string(),
                    )
                })
        }

        fn handle(&self, kind: HandleKind) -> HandleRef {
            HandleRef {
                handle: self.next_handle.fetch_add(1, Ordering::SeqCst) + 1,
                kind,
                owner_controller: self.id.clone(),
            }
        }

        pub(crate) fn request(
            task: &NodeTask,
            provider: &dyn RuntimeDataProvider,
            data_port: &str,
            feature_only: bool,
        ) -> Result<NumericViewRequest> {
            let bindings = task
                .node_plan
                .data_bindings
                .iter()
                .filter(|binding| binding.input_name == data_port)
                .collect::<Vec<_>>();
            let [binding] = bindings.as_slice() else {
                return Err(DagMlError::RuntimeValidation(format!(
                    "portable Methods node `{}` requires exactly one `{data_port}` DataBinding",
                    task.node_plan.node_id,
                )));
            };
            let identity = provider.training_data_identity(binding)?;
            if task.phase != Phase::Predict && !feature_only && identity.is_none() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "portable Methods PLS provider did not attest target-bound DataBinding `{}.{}` for {:?}",
                    binding.node_id, binding.input_name, task.phase
                )));
            }
            let data_view_key = format!("data:{data_port}");
            let fit_view = task.data_views.get(data_port).or_else(|| task.data_views.get(&data_view_key)).cloned().ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "portable Methods node `{}` requires its scheduler-created `{data_port}` data view (available: {:?})",
                    task.node_plan.node_id,
                    task.data_views.keys().collect::<Vec<_>>(),
                ))
            })?;
            let prediction_view = if task.phase == Phase::FitCv {
                let validation_view_key = format!("data:{data_port}:validation");
                let validation_key = format!("{data_port}:validation");
                Some(task.data_views.get(&validation_key).or_else(|| task.data_views.get(&validation_view_key)).cloned().ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "portable Methods node `{}` requires its scheduler-created `{data_port}` validation view",
                        task.node_plan.node_id,
                    ))
                })?)
            } else {
                None
            };
            let request = NumericViewRequest {
                node_id: task.node_plan.node_id.clone(),
                phase: task.phase,
                variant_id: task.variant_id.clone(),
                fold_id: task.fold_id.clone(),
                binding: (*binding).clone(),
                identity,
                feature_only,
                fit_view,
                prediction_view,
            };
            request.validate()?;
            Ok(request)
        }

        fn params(task: &NodeTask) -> Result<MethodsPlsParams> {
            methods_pls_params(&task.node_plan.params).map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                    "portable Methods PLS node `{}` has invalid parameters: {error}",
                    task.node_plan.node_id
                ))
            })
        }

        fn validate_descriptor_for_task(
            task: &NodeTask,
            descriptor: Option<&dag_ml_core::runtime::NativePredictorDescriptorV1>,
        ) -> Result<()> {
            validate_methods_pls_descriptor_against_params(&task.node_plan.params, descriptor)
                .map_err(|error| {
                    DagMlError::RuntimeValidation(format!(
                        "portable Methods PLS node `{}` descriptor mismatch: {error}",
                        task.node_plan.node_id
                    ))
                })
        }

        fn native_error(operation: &str, error: n4m::Error) -> DagMlError {
            DagMlError::RuntimeValidation(format!(
                "portable Methods PLS {operation} failed: {error}"
            ))
        }

        fn operator_error(operation: &str, error: n4m::Error) -> DagMlError {
            call_error(error, |error| Self::native_error(operation, error))
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    impl MethodsPlsController {
        fn fit(task: &NodeTask, data: &NumericViewData) -> Result<(Context, Model)> {
            let context =
                Context::new().map_err(|error| Self::native_error("context_create", error))?;
            let mut config =
                Config::new().map_err(|error| Self::native_error("config_create", error))?;
            let params = Self::params(task)?;
            config
                .set_n_components(params.n_components)
                .map_err(|error| Self::native_error("config_set_n_components", error))?;
            if let Some(pipeline) = params.pipeline {
                config
                    .set_snv_savgol_pipeline(pipeline.savgol_window, pipeline.savgol_poly_degree)
                    .map_err(|error| Self::native_error("config_set_snv_savgol_pipeline", error))?;
            }
            let x = MatrixRef::row_major(&data.fit.x.values, data.fit.x.rows, data.fit.x.cols)
                .map_err(|error| Self::native_error("fit_x_matrix", error))?;
            let targets = data.fit.y.as_ref().ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "portable Methods PLS fit requires targets".to_string(),
                )
            })?;
            let y = MatrixRef::row_major(&targets.values, targets.rows, targets.cols)
                .map_err(|error| Self::native_error("fit_y_matrix", error))?;
            let model = Model::fit(&context, &config, x, y)
                .map_err(|error| Self::operator_error("fit", error))?;
            Ok((context, model))
        }

        fn predict(
            context: &Context,
            model: &Model,
            data: &dag_ml_core::runtime::NumericView,
        ) -> Result<Vec<Vec<f64>>> {
            let x = MatrixRef::row_major(&data.x.values, data.x.rows, data.x.cols)
                .map_err(|error| Self::native_error("predict_x_matrix", error))?;
            let prediction = model
                .predict(context, x)
                .map_err(|error| Self::operator_error("predict", error))?;
            Ok(prediction
                .data
                .chunks(prediction.cols)
                .map(|row| row.to_vec())
                .collect())
        }

        fn result(
            &self,
            task: &NodeTask,
            dataset: &dag_ml_core::runtime::NumericView,
            values: Vec<Vec<f64>>,
            artifact: Option<(ArtifactRef, HandleRef)>,
            partition: PredictionPartition,
        ) -> Result<NodeResult> {
            let prediction = PredictionBlock {
                prediction_id: Some(format!(
                    "methods-pls:{}:{}:{}",
                    task.node_plan.node_id,
                    task.phase.as_str(),
                    task.fold_id
                        .as_ref()
                        .map(|id| id.as_str())
                        .unwrap_or("full")
                )),
                producer_node: task.node_plan.node_id.clone(),
                producer_port: Some("oof".to_string()),
                partition,
                fold_id: (task.phase == Phase::FitCv)
                    .then(|| task.fold_id.clone())
                    .flatten(),
                sample_ids: dataset.sample_ids.clone(),
                values,
                target_names: dataset.target_names.clone(),
            };
            let regression_targets = if task.phase == Phase::FitCv {
                let targets = dataset.y.as_ref().ok_or_else(|| {
                    DagMlError::RuntimeValidation(
                        "portable Methods PLS FIT_CV requires validation targets".to_string(),
                    )
                })?;
                vec![RegressionTargetBlock {
                    validity_masks: None,
                    level: PredictionLevel::Sample,
                    unit_ids: dataset
                        .sample_ids
                        .iter()
                        .cloned()
                        .map(PredictionUnitId::Sample)
                        .collect(),
                    values: targets
                        .values
                        .chunks(targets.cols)
                        .map(|row| row.to_vec())
                        .collect(),
                    target_names: dataset.target_names.clone(),
                }]
            } else {
                Vec::new()
            };
            let (artifacts, artifact_handles) = artifact
                .map(|(artifact, handle)| {
                    (
                        vec![artifact.clone()],
                        BTreeMap::from([(artifact.id, handle)]),
                    )
                })
                .unwrap_or_default();
            let artifact_refs = artifacts.clone();
            Ok(NodeResult {
                schema_version: None,
                classification_probabilities: Vec::new(),
                consumed_data_views: std::collections::BTreeMap::new(),
                node_id: task.node_plan.node_id.clone(),
                outputs: BTreeMap::from([("oof".to_string(), self.handle(HandleKind::Prediction))]),
                predictions: vec![prediction],
                observation_predictions: Vec::new(),
                aggregated_predictions: Vec::new(),
                explanations: Vec::new(),
                shape_deltas: Vec::new(),
                artifacts,
                artifact_handles,
                fit_influence_diagnostics: Vec::new(),
                regression_targets,
                procedure_results: Vec::new(),
                operator_elapsed_ns: None,
                rows_without_prediction: Default::default(),
                lineage: LineageRecord {
                    record_id: LineageId::new(format!(
                        "lineage:methods-pls:{}:{}:{}:{}",
                        task.node_plan.node_id,
                        task.phase.as_str(),
                        task.variant_id
                            .as_ref()
                            .map(|id| id.as_str())
                            .unwrap_or("base"),
                        task.fold_id
                            .as_ref()
                            .map(|id| id.as_str())
                            .unwrap_or("full")
                    ))
                    .expect("valid native PLS lineage id"),
                    run_id: task.run_id.clone(),
                    node_id: task.node_plan.node_id.clone(),
                    phase: task.phase,
                    controller_id: self.id.clone(),
                    controller_version: task.node_plan.controller_version.clone(),
                    variant_id: task.variant_id.clone(),
                    fold_id: task.fold_id.clone(),
                    branch_path: task.branch_path.clone(),
                    input_lineage: Vec::new(),
                    artifact_refs,
                    params_fingerprint: task.node_plan.params_fingerprint.clone(),
                    data_model_shape_fingerprint: None,
                    aggregation_policy_fingerprint: None,
                    seed: task.seed,
                    unsafe_flags: BTreeSet::new(),
                    metrics: BTreeMap::new(),
                    loss_attestations: Vec::new(),
                    early_stopping_records: Vec::new(),
                    fit_observation: None,
                    target_domain: None,
                },
            })
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    impl RuntimeController for MethodsPlsController {
        fn controller_id(&self) -> &ControllerId {
            &self.id
        }

        fn export_artifact_payload(&self, artifact_id: &ArtifactId) -> Result<Option<StateBytes>> {
            Ok(self
                .exported_n4mm_by_artifact
                .lock()
                .map_err(|_| {
                    DagMlError::RuntimeValidation(
                        "portable Methods PLS N4MM sidecar lock poisoned".to_string(),
                    )
                })?
                .remove(artifact_id))
        }

        fn hydrate_artifact_payload(
            &self,
            request: &dag_ml_core::runtime::ArtifactMaterializationRequest,
            payload: &StateBytes,
        ) -> Result<HandleRef> {
            self.runtime.ensure_n4mm_compatible(&request.artifact)?;
            if request.artifact.controller_id != self.id
                || request.artifact.kind != "n4m_model"
                || request.artifact.backend != Some(ArtifactBackend::Raw)
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "portable Methods PLS cannot hydrate non-N4MM artifact `{}`",
                    request.artifact.id
                )));
            }
            if payload.sha256()
                != request
                    .artifact
                    .content_fingerprint
                    .as_deref()
                    .unwrap_or_default()
                || request.artifact.size_bytes != Some(payload.len() as u64)
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "portable Methods PLS payload `{}` does not match its artifact reference",
                    request.artifact.id
                )));
            }
            let inspected =
                inspect_methods_native_predictor_descriptor_v1(&request.artifact, payload)?;
            let expected = request.artifact.native_predictor_descriptor.as_ref();
            if expected.is_some_and(|expected| expected != &inspected)
                || (expected.is_none() && inspected.pipeline.is_some())
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "portable Methods PLS payload `{}` does not match its inspected predictor descriptor",
                    request.artifact.id
                )));
            }
            // Import once at hydration time to reject corrupt bytes before any
            // task executes. Prediction imports again into its task-local
            // native context, which avoids retaining native model handles.
            let context = Context::new()
                .map_err(|error| Self::native_error("hydrate_context_create", error))?;
            Model::import_n4mm(&context, payload)
                .map_err(|error| Self::native_error("hydrate_import_n4mm", error))?;
            let handle = self.handle(HandleKind::Model);
            self.hydrated_n4mm_by_handle
                .lock()
                .map_err(|_| {
                    DagMlError::RuntimeValidation(
                        "portable Methods PLS hydrated N4MM lock poisoned".to_string(),
                    )
                })?
                .insert(handle.handle, payload.clone());
            Ok(handle)
        }

        fn release_hydrated_artifact_payload(&self, handle: &HandleRef) -> Result<()> {
            if handle.kind != HandleKind::Model || handle.owner_controller != self.id {
                return Err(DagMlError::RuntimeValidation(format!(
                    "portable Methods PLS cannot release foreign hydrated handle {}",
                    handle.handle
                )));
            }
            // Successful PREDICT consumes the entry itself. Replay rollback
            // reaches this same hook before invocation or after an error, so
            // absence is deliberately idempotent rather than an ownership
            // failure.
            self.hydrated_n4mm_by_handle
                .lock()
                .map_err(|_| {
                    DagMlError::RuntimeValidation(
                        "portable Methods PLS hydrated N4MM lock poisoned".to_string(),
                    )
                })?
                .remove(&handle.handle);
            Ok(())
        }

        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            Err(DagMlError::RuntimeValidation(format!(
                "portable Methods PLS node `{}` requires a RuntimeDataProvider numeric view",
                task.node_plan.node_id
            )))
        }

        fn invoke_with_data_provider(
            &self,
            task: &NodeTask,
            provider: &dyn RuntimeDataProvider,
        ) -> Result<NodeResult> {
            if task.node_plan.kind != dag_ml_core::graph::NodeKind::Model {
                return Err(DagMlError::RuntimeValidation(
                    "portable Methods PLS controller only serves model nodes".to_string(),
                ));
            }
            refuse_residual_targets(task)?;
            let request = Self::request(task, provider, "x", false)?;
            provider.preflight_numeric_view(&request)?;
            let data = provider.numeric_view(&request)?;
            data.validate_for(&request)?;
            for rows in [Some(&data.fit), data.prediction.as_ref()]
                .into_iter()
                .flatten()
            {
                rows.x.validate("the features")?; // A missing value has no meaning here.
            }
            match task.phase {
                Phase::FitCv | Phase::Refit => {
                    let (context, model) = Self::fit(task, &data)?;
                    let prediction_data = data.prediction.as_ref().unwrap_or(&data.fit);
                    let values = Self::predict(&context, &model, prediction_data)?;
                    let artifact = if task.phase == Phase::Refit {
                        let bytes = model
                            .export_n4mm()
                            .map_err(|error| Self::native_error("export_n4mm", error))?;
                        let native_predictor_descriptor =
                            inspect_methods_native_predictor_bytes_v1(&self.id, &bytes)?;
                        Self::validate_descriptor_for_task(
                            task,
                            Some(&native_predictor_descriptor),
                        )?;
                        let handle = self.handle(HandleKind::Model);
                        let fingerprint = format!("{:x}", Sha256::digest(&bytes));
                        let id = ArtifactId::new(format!(
                            "artifact:methods-pls:{}:refit",
                            task.node_plan.node_id
                        ))
                        .map_err(|error| DagMlError::RuntimeValidation(error.to_string()))?;
                        self.exported_n4mm_by_artifact
                            .lock()
                            .map_err(|_| {
                                DagMlError::RuntimeValidation(
                                    "portable Methods PLS N4MM sidecar lock poisoned".to_string(),
                                )
                            })?
                            .insert(id.clone(), StateBytes::from(bytes.clone()));
                        Some((
                            ArtifactRef {
                                id,
                                kind: "n4m_model".to_string(),
                                controller_id: self.id.clone(),
                                backend: Some(ArtifactBackend::Raw),
                                // Archive V2 P0 has a closed native Methods namespace.  This
                                // URI is part of the signed portable package, so emitting the
                                // final archive member path here prevents a writer from
                                // translating or duplicating an artifact reference later.
                                uri: Some(format!(
                                    "methods/{}.n4mm",
                                    task.node_plan.node_id.as_str().replace(':', "_")
                                )),
                                content_fingerprint: Some(fingerprint),
                                size_bytes: Some(bytes.len() as u64),
                                plugin: None,
                                plugin_version: None,
                                abi_major: Some(METHODS_ABI_MAJOR),
                                abi_min_minor: Some(
                                    if native_predictor_descriptor.format_version == 3 {
                                        METHODS_COMPONENT_RESOLUTION_N4MM_MIN_ABI_MINOR
                                    } else if native_predictor_descriptor.pipeline.is_some() {
                                        METHODS_PIPELINE_N4MM_MIN_ABI_MINOR
                                    } else {
                                        METHODS_PLS_N4MM_MIN_ABI_MINOR
                                    },
                                ),
                                native_predictor_descriptor: Some(native_predictor_descriptor),
                                native_estimator_descriptor: None,
                            },
                            handle,
                        ))
                    } else {
                        None
                    };
                    let partition = match task.phase {
                        Phase::FitCv => PredictionPartition::Validation,
                        // A REFIT prediction view is an explicitly held-out
                        // output cohort.  Without one, the final model's
                        // full-train output is a Final block and must never be
                        // misdelivered as a stacking test feature.
                        Phase::Refit if data.prediction.is_some() => PredictionPartition::Test,
                        Phase::Refit | Phase::Predict => PredictionPartition::Final,
                        _ => unreachable!("match arm admits only FIT_CV/REFIT"),
                    };
                    self.result(task, prediction_data, values, artifact, partition)
                }
                Phase::Predict => {
                    let artifact = task.artifact_inputs.values().find(|artifact| artifact.controller_id == self.id).ok_or_else(|| DagMlError::RuntimeValidation("portable Methods PLS PREDICT requires its retained N4MM artifact reference".to_string()))?;
                    Self::validate_descriptor_for_task(
                        task,
                        artifact.artifact.native_predictor_descriptor.as_ref(),
                    )?;
                    let handle = task
                        .input_handles
                        .get(&dag_ml_core::runtime::refit_artifact_input_key(&artifact.artifact.id))
                        .ok_or_else(|| {
                            DagMlError::RuntimeValidation(
                                "portable Methods PLS PREDICT requires a hydrated N4MM runtime handle"
                                    .to_string(),
                            )
                        })?;
                    // Several batches read the bytes, which the controller keeps until
                    // the opened model releases them.
                    let bytes = self.hydrated_n4mm_by_handle.lock().map_err(|_| DagMlError::RuntimeValidation("portable Methods PLS hydrated N4MM lock poisoned".to_string()))?.get(&handle.handle).cloned().ok_or_else(|| DagMlError::RuntimeValidation("portable Methods PLS PREDICT requires N4MM bytes hydrated from the execution bundle in this controller instance".to_string()))?;
                    let context = Context::new()
                        .map_err(|error| Self::native_error("context_create", error))?;
                    let model = Model::import_n4mm(&context, &bytes)
                        .map_err(|error| Self::native_error("import_n4mm", error))?;
                    let values = Self::predict(&context, &model, &data.fit)?;
                    self.result(task, &data.fit, values, None, PredictionPartition::Final)
                }
                _ => Err(DagMlError::RuntimeValidation(
                    "portable Methods PLS supports FIT_CV, REFIT, and PREDICT only".to_string(),
                )),
            }
        }
    }

    /// Native Ridge meta-model for scheduler-owned nested stacking.
    ///
    /// This controller is intentionally separate from [`MethodsPlsController`]:
    /// its numerical feature matrix is built solely from identity-aligned OOF
    /// predictions delivered in [`NodeTask::prediction_inputs`]. The raw
    /// provider matrix is never read as a Ridge feature, so an upstream raw
    /// data view cannot accidentally bypass the nested-stacking leakage
    /// boundary.
    pub struct MethodsRidgeController {
        id: ControllerId,
        runtime: MethodsRuntime,
        next_handle: AtomicU64,
        exported_n4mm_by_artifact: Mutex<BTreeMap<ArtifactId, StateBytes>>,
        hydrated_n4mm_by_handle: Mutex<BTreeMap<u64, StateBytes>>,
    }

    struct RidgePredictionOutput {
        sample_ids: Vec<dag_ml_core::SampleId>,
        target_names: Vec<String>,
        values: Vec<Vec<f64>>,
        partition: PredictionPartition,
    }

    impl MethodsRidgeController {
        pub fn new(runtime: MethodsRuntime) -> Self {
            Self {
                id: ControllerId::new(METHODS_RIDGE_CONTROLLER_ID)
                    .expect("Methods Ridge controller id is valid"),
                runtime,
                next_handle: AtomicU64::new(0),
                exported_n4mm_by_artifact: Mutex::new(BTreeMap::new()),
                hydrated_n4mm_by_handle: Mutex::new(BTreeMap::new()),
            }
        }

        fn handle(&self, kind: HandleKind) -> HandleRef {
            HandleRef {
                handle: self.next_handle.fetch_add(1, Ordering::SeqCst) + 1,
                kind,
                owner_controller: self.id.clone(),
            }
        }

        fn lambda(task: &NodeTask) -> Result<f64> {
            let lambda = task
                .node_plan
                .params
                .get("ridge_lambda")
                .and_then(serde_json::Value::as_f64)
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "portable Methods Ridge node `{}` requires finite numeric `ridge_lambda`",
                        task.node_plan.node_id
                    ))
                })?;
            if !lambda.is_finite() || lambda < 0.0 {
                return Err(DagMlError::RuntimeValidation(
                    "portable Methods Ridge `ridge_lambda` must be finite and non-negative"
                        .to_string(),
                ));
            }
            Ok(lambda)
        }

        fn fit(
            task: &NodeTask,
            features: &dag_ml_core::runtime::NumericMatrix,
            targets: &dag_ml_core::runtime::NumericMatrix,
        ) -> Result<(Context, Model)> {
            let context = Context::new().map_err(|error| {
                MethodsPlsController::native_error("ridge_context_create", error)
            })?;
            let mut config = Config::new().map_err(|error| {
                MethodsPlsController::native_error("ridge_config_create", error)
            })?;
            // Without `scale_x`, the inputs are scaled. The Python SDK writes false for scikit-learn's Ridge.
            if let Some(scale_x) = task.node_plan.params.get("scale_x") {
                let scale_x = scale_x.as_bool().ok_or_else(|| {
                    DagMlError::RuntimeValidation(
                        "portable Methods Ridge `scale_x` must be true or false".to_string(),
                    )
                })?;
                config.set_scale_x(scale_x).map_err(|error| {
                    MethodsPlsController::native_error("ridge_config_scale_x", error)
                })?;
            }
            let x = MatrixRef::row_major(&features.values, features.rows, features.cols)
                .map_err(|error| MethodsPlsController::native_error("ridge_fit_features", error))?;
            let y = MatrixRef::row_major(&targets.values, targets.rows, targets.cols)
                .map_err(|error| MethodsPlsController::native_error("ridge_fit_targets", error))?;
            let model = Model::fit_ridge(&context, &config, x, y, Self::lambda(task)?)
                .map_err(|error| MethodsPlsController::operator_error("ridge_fit", error))?;
            Ok((context, model))
        }

        fn predict(
            context: &Context,
            model: &Model,
            features: &dag_ml_core::runtime::NumericMatrix,
        ) -> Result<Vec<Vec<f64>>> {
            let x = MatrixRef::row_major(&features.values, features.rows, features.cols).map_err(
                |error| MethodsPlsController::native_error("ridge_predict_features", error),
            )?;
            let prediction = model
                .predict(context, x)
                .map_err(|error| MethodsPlsController::operator_error("ridge_predict", error))?;
            Ok(prediction
                .data
                .chunks(prediction.cols)
                .map(|row| row.to_vec())
                .collect())
        }

        fn result(
            &self,
            task: &NodeTask,
            output: RidgePredictionOutput,
            targets: Option<&dag_ml_core::runtime::NumericMatrix>,
            artifact: Option<(ArtifactRef, HandleRef)>,
        ) -> Result<NodeResult> {
            let regression_targets = if task.phase == Phase::FitCv {
                let targets = targets.ok_or_else(|| {
                    DagMlError::RuntimeValidation(
                        "portable Methods Ridge FIT_CV requires validation targets".to_string(),
                    )
                })?;
                vec![RegressionTargetBlock {
                    validity_masks: None,
                    level: PredictionLevel::Sample,
                    unit_ids: output
                        .sample_ids
                        .iter()
                        .cloned()
                        .map(PredictionUnitId::Sample)
                        .collect(),
                    values: targets
                        .values
                        .chunks(targets.cols)
                        .map(|row| row.to_vec())
                        .collect(),
                    target_names: output.target_names.clone(),
                }]
            } else {
                Vec::new()
            };
            let (artifacts, artifact_handles) = artifact
                .map(|(artifact, handle)| {
                    (
                        vec![artifact.clone()],
                        BTreeMap::from([(artifact.id, handle)]),
                    )
                })
                .unwrap_or_default();
            let artifact_refs = artifacts.clone();
            Ok(NodeResult {
                schema_version: None,
                classification_probabilities: Vec::new(),
                consumed_data_views: std::collections::BTreeMap::new(),
                node_id: task.node_plan.node_id.clone(),
                outputs: BTreeMap::from([("oof".to_string(), self.handle(HandleKind::Prediction))]),
                predictions: vec![PredictionBlock {
                    prediction_id: Some(format!(
                        "methods-ridge:{}:{}:{}",
                        task.node_plan.node_id,
                        task.phase.as_str(),
                        task.fold_id
                            .as_ref()
                            .map(|id| id.as_str())
                            .unwrap_or("full")
                    )),
                    producer_node: task.node_plan.node_id.clone(),
                    producer_port: Some("oof".to_string()),
                    partition: output.partition,
                    fold_id: (task.phase == Phase::FitCv)
                        .then(|| task.fold_id.clone())
                        .flatten(),
                    sample_ids: output.sample_ids,
                    values: output.values,
                    target_names: output.target_names,
                }],
                observation_predictions: Vec::new(),
                aggregated_predictions: Vec::new(),
                explanations: Vec::new(),
                shape_deltas: Vec::new(),
                artifacts,
                artifact_handles,
                fit_influence_diagnostics: Vec::new(),
                regression_targets,
                procedure_results: Vec::new(),
                operator_elapsed_ns: None,
                rows_without_prediction: Default::default(),
                lineage: LineageRecord {
                    record_id: LineageId::new(format!(
                        "lineage:methods-ridge:{}:{}:{}:{}",
                        task.node_plan.node_id,
                        task.phase.as_str(),
                        task.variant_id
                            .as_ref()
                            .map(|id| id.as_str())
                            .unwrap_or("base"),
                        task.fold_id
                            .as_ref()
                            .map(|id| id.as_str())
                            .unwrap_or("full")
                    ))
                    .expect("valid native Ridge lineage id"),
                    run_id: task.run_id.clone(),
                    node_id: task.node_plan.node_id.clone(),
                    phase: task.phase,
                    controller_id: self.id.clone(),
                    controller_version: task.node_plan.controller_version.clone(),
                    variant_id: task.variant_id.clone(),
                    fold_id: task.fold_id.clone(),
                    branch_path: task.branch_path.clone(),
                    input_lineage: Vec::new(),
                    artifact_refs,
                    params_fingerprint: task.node_plan.params_fingerprint.clone(),
                    data_model_shape_fingerprint: None,
                    aggregation_policy_fingerprint: None,
                    seed: task.seed,
                    unsafe_flags: BTreeSet::new(),
                    metrics: BTreeMap::new(),
                    loss_attestations: Vec::new(),
                    early_stopping_records: Vec::new(),
                    fit_observation: None,
                    target_domain: None,
                },
            })
        }
    }

    impl RuntimeController for MethodsRidgeController {
        fn controller_id(&self) -> &ControllerId {
            &self.id
        }

        fn export_artifact_payload(&self, artifact_id: &ArtifactId) -> Result<Option<StateBytes>> {
            Ok(self
                .exported_n4mm_by_artifact
                .lock()
                .map_err(|_| {
                    DagMlError::RuntimeValidation(
                        "portable Methods Ridge N4MM sidecar lock poisoned".to_string(),
                    )
                })?
                .remove(artifact_id))
        }

        fn hydrate_artifact_payload(
            &self,
            request: &dag_ml_core::runtime::ArtifactMaterializationRequest,
            payload: &StateBytes,
        ) -> Result<HandleRef> {
            self.runtime.ensure_n4mm_compatible(&request.artifact)?;
            if request.artifact.controller_id != self.id
                || request.artifact.kind != "n4m_model"
                || request.artifact.backend != Some(ArtifactBackend::Raw)
                || payload.sha256()
                    != request
                        .artifact
                        .content_fingerprint
                        .as_deref()
                        .unwrap_or_default()
                || request.artifact.size_bytes != Some(payload.len() as u64)
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "portable Methods Ridge payload `{}` does not match its N4MM artifact reference",
                    request.artifact.id
                )));
            }
            let inspected =
                inspect_methods_native_predictor_descriptor_v1(&request.artifact, payload)?;
            if request
                .artifact
                .native_predictor_descriptor
                .as_ref()
                .is_some_and(|expected| expected != &inspected)
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "portable Methods Ridge payload `{}` does not match its inspected predictor descriptor",
                    request.artifact.id
                )));
            }
            let context = Context::new().map_err(|error| {
                MethodsPlsController::native_error("ridge_hydrate_context_create", error)
            })?;
            Model::import_n4mm(&context, payload).map_err(|error| {
                MethodsPlsController::native_error("ridge_hydrate_import_n4mm", error)
            })?;
            let handle = self.handle(HandleKind::Model);
            self.hydrated_n4mm_by_handle
                .lock()
                .map_err(|_| {
                    DagMlError::RuntimeValidation(
                        "portable Methods Ridge hydrated N4MM lock poisoned".to_string(),
                    )
                })?
                .insert(handle.handle, payload.clone());
            Ok(handle)
        }

        fn release_hydrated_artifact_payload(&self, handle: &HandleRef) -> Result<()> {
            if handle.kind != HandleKind::Model || handle.owner_controller != self.id {
                return Err(DagMlError::RuntimeValidation(format!(
                    "portable Methods Ridge cannot release foreign hydrated handle {}",
                    handle.handle
                )));
            }
            self.hydrated_n4mm_by_handle
                .lock()
                .map_err(|_| {
                    DagMlError::RuntimeValidation(
                        "portable Methods Ridge hydrated N4MM lock poisoned".to_string(),
                    )
                })?
                .remove(&handle.handle);
            Ok(())
        }

        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            Err(DagMlError::RuntimeValidation(format!(
                "portable Methods Ridge node `{}` requires a RuntimeDataProvider numeric view",
                task.node_plan.node_id
            )))
        }

        fn invoke_with_data_provider(
            &self,
            task: &NodeTask,
            provider: &dyn RuntimeDataProvider,
        ) -> Result<NodeResult> {
            if task.node_plan.kind != dag_ml_core::graph::NodeKind::Model {
                return Err(DagMlError::RuntimeValidation(
                    "portable Methods Ridge controller only serves model nodes".to_string(),
                ));
            }
            refuse_residual_targets(task)?;
            // `merge_model` has prediction ports plus the canonical original-data
            // port.  Ridge uses this view only to attest sample identity and
            // targets; its feature matrix is exclusively the declared OOF inputs.
            let request = MethodsPlsController::request(task, provider, "x_original", false)?;
            provider.preflight_numeric_view(&request)?;
            let data = provider.numeric_view(&request)?;
            data.validate_for(&request)?;
            let node = &task.node_plan.node_id;
            let deliveries = stacking_deliveries(node, &task.phase, &task.prediction_inputs)?;
            // Affine export binds each coefficient to the corresponding
            // zero-padded base key. A projected/ordered layout or per-fold
            // Test delivery needs a different controller contract.
            if !task.stacking_features.is_empty()
                || deliveries.contains_key(&StackingDelivery::Test)
            {
                return Err(DagMlError::RuntimeValidation(
                    "portable Methods Ridge expects canonical dense features without FIT_CV test inputs"
                        .into(),
                ));
            }
            if deliveries.values().any(|inputs| inputs.len() < 2) {
                return Err(DagMlError::RuntimeValidation(
                    "portable Methods Ridge requires predictions from at least two base producers"
                        .into(),
                ));
            }
            use StackingDelivery::{Oof, Outer, Predict, Refit};
            match task.phase {
                Phase::FitCv => {
                    let prediction = data.prediction.as_ref().ok_or_else(|| {
                        DagMlError::RuntimeValidation(
                            "portable Methods Ridge FIT_CV requires a validation data view"
                                .to_string(),
                        )
                    })?;
                    let fit_features =
                        dense_stacking_matrix(node, Oof, &deliveries[&Oof], &data.fit.sample_ids)?;
                    let validation_features = dense_stacking_matrix(
                        node,
                        Outer,
                        &deliveries[&Outer],
                        &prediction.sample_ids,
                    )?;
                    let targets = data.fit.y.as_ref().ok_or_else(|| {
                        DagMlError::RuntimeValidation(
                            "portable Methods Ridge FIT_CV requires fitting targets".to_string(),
                        )
                    })?;
                    let validation_targets = prediction.y.as_ref().ok_or_else(|| {
                        DagMlError::RuntimeValidation(
                            "portable Methods Ridge FIT_CV requires validation targets".to_string(),
                        )
                    })?;
                    let (context, model) = Self::fit(task, &fit_features, targets)?;
                    let values = Self::predict(&context, &model, &validation_features)?;
                    Self::result(
                        self,
                        task,
                        RidgePredictionOutput {
                            sample_ids: prediction.sample_ids.clone(),
                            target_names: prediction.target_names.clone(),
                            values,
                            partition: PredictionPartition::Validation,
                        },
                        Some(validation_targets),
                        None,
                    )
                }
                Phase::Refit => {
                    let fit_features =
                        dense_stacking_matrix(node, Oof, &deliveries[&Oof], &data.fit.sample_ids)?;
                    let targets = data.fit.y.as_ref().ok_or_else(|| {
                        DagMlError::RuntimeValidation(
                            "portable Methods Ridge REFIT requires targets".to_string(),
                        )
                    })?;
                    let (context, model) = Self::fit(task, &fit_features, targets)?;
                    let (output_ids, values, partition) =
                        if let Some(refit) = deliveries.get(&Refit) {
                            let output_ids =
                                &refit.values().next().expect("nonempty delivery").sample_ids;
                            let features = dense_stacking_matrix(node, Refit, refit, output_ids)?;
                            (
                                output_ids.clone(),
                                Self::predict(&context, &model, &features)?,
                                PredictionPartition::Test,
                            )
                        } else {
                            // A normal native full refit has no held-out test
                            // cohort.  Reuse the OOF feature rows only to expose
                            // the final model's training-universe output; they are
                            // never delivered back into FIT_CV or as a test input.
                            (
                                data.fit.sample_ids.clone(),
                                Self::predict(&context, &model, &fit_features)?,
                                PredictionPartition::Final,
                            )
                        };
                    let bytes = model.export_n4mm().map_err(|error| {
                        MethodsPlsController::native_error("ridge_export_n4mm", error)
                    })?;
                    let native_predictor_descriptor =
                        inspect_methods_native_predictor_bytes_v1(&self.id, &bytes)?;
                    let id = ArtifactId::new(format!(
                        "artifact:methods-ridge:{}:refit",
                        task.node_plan.node_id
                    ))
                    .map_err(|error| DagMlError::RuntimeValidation(error.to_string()))?;
                    let handle = self.handle(HandleKind::Model);
                    self.exported_n4mm_by_artifact
                        .lock()
                        .map_err(|_| {
                            DagMlError::RuntimeValidation(
                                "portable Methods Ridge N4MM sidecar lock poisoned".to_string(),
                            )
                        })?
                        .insert(id.clone(), StateBytes::from(bytes.clone()));
                    let artifact = ArtifactRef {
                        id,
                        kind: "n4m_model".to_string(),
                        controller_id: self.id.clone(),
                        backend: Some(ArtifactBackend::Raw),
                        uri: Some(format!(
                            "methods/{}.n4mm",
                            task.node_plan.node_id.as_str().replace(':', "_")
                        )),
                        content_fingerprint: Some(format!("{:x}", Sha256::digest(&bytes))),
                        size_bytes: Some(bytes.len() as u64),
                        plugin: None,
                        plugin_version: None,
                        abi_major: Some(METHODS_ABI_MAJOR),
                        abi_min_minor: Some(METHODS_IMPORTED_LINEAR_N4MM_MIN_ABI_MINOR),
                        native_predictor_descriptor: Some(native_predictor_descriptor),
                        native_estimator_descriptor: None,
                    };
                    Self::result(
                        self,
                        task,
                        RidgePredictionOutput {
                            sample_ids: output_ids,
                            target_names: data.fit.target_names.clone(),
                            values,
                            partition,
                        },
                        None,
                        Some((artifact, handle)),
                    )
                }
                Phase::Predict => {
                    let features = dense_stacking_matrix(
                        node,
                        Predict,
                        &deliveries[&Predict],
                        &data.fit.sample_ids,
                    )?;
                    let artifact = task.artifact_inputs.values().find(|artifact| artifact.controller_id == self.id).ok_or_else(|| DagMlError::RuntimeValidation("portable Methods Ridge PREDICT requires its retained N4MM artifact reference".to_string()))?;
                    let handle = task.input_handles.get(&dag_ml_core::runtime::refit_artifact_input_key(&artifact.artifact.id)).ok_or_else(|| DagMlError::RuntimeValidation("portable Methods Ridge PREDICT requires a hydrated N4MM runtime handle".to_string()))?;
                    let bytes = self.hydrated_n4mm_by_handle.lock().map_err(|_| DagMlError::RuntimeValidation("portable Methods Ridge hydrated N4MM lock poisoned".to_string()))?.get(&handle.handle).cloned().ok_or_else(|| DagMlError::RuntimeValidation("portable Methods Ridge PREDICT requires N4MM bytes hydrated from the execution bundle in this controller instance".to_string()))?;
                    let context = Context::new().map_err(|error| {
                        MethodsPlsController::native_error("ridge_predict_context_create", error)
                    })?;
                    let model = Model::import_n4mm(&context, &bytes).map_err(|error| {
                        MethodsPlsController::native_error("ridge_predict_import_n4mm", error)
                    })?;
                    let values = Self::predict(&context, &model, &features)?;
                    Self::result(
                        self,
                        task,
                        RidgePredictionOutput {
                            sample_ids: data.fit.sample_ids.clone(),
                            target_names: data.fit.target_names.clone(),
                            values,
                            partition: PredictionPartition::Final,
                        },
                        None,
                        None,
                    )
                }
                _ => Err(DagMlError::RuntimeValidation(
                    "portable Methods Ridge supports FIT_CV, REFIT, and PREDICT only".to_string(),
                )),
            }
        }
    }
}

pub use pls_controller::{MethodsPlsController, MethodsRidgeController};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn methods_pls_refuses_noncanonical_historical_sklearn_defaults() {
        let mut params: BTreeMap<String, serde_json::Value> = serde_json::from_str(include_str!(
            "../../../tests/fixtures/methods/package/studio_pls_regression_v1_params.json"
        ))
        .unwrap();
        params.insert("scale".to_string(), serde_json::json!(false));

        assert!(methods_pls_params(&params)
            .unwrap_err()
            .to_string()
            .contains("historical sklearn parameters must keep canonical defaults"));
    }
}

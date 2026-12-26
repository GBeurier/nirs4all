#[path = "support/methods.rs"]
mod test_runtime;
use dag_ml_core::*;
use nirs4all::methods::{
    build_native_predictor_facets, build_native_refit_facets,
    execute_loaded_methods_portable_refit_replay_v3, execute_loaded_methods_predictor_replay,
    inspect_methods_role_pipeline_params, methods_estimator_host_controller_specs,
    methods_pls_role_pipeline_contract, register_methods, validate_methods_training_controls,
    validate_selected_native_closure, FacetMemberSource, MethodsHpoController,
    MethodsNativeRegressionController, MethodsPlsController, MethodsPortablePredictorReplayInput,
    MethodsPortableRefitReplayInputV3, MethodsRuntime, NativePackageClosure,
    METHODS_NATIVE_REGRESSION_CONTROLLER, METHODS_PLS_CONTROLLER_ID, METHODS_PLS_ROLE_PROFILE,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

fn native_training_facets(
    outcome: &TrainingOutcome,
    package: &PortablePredictorPackage,
) -> FacetResult<ArtifactFacetExport> {
    build_native_predictor_facets(
        &stable_json_bytes(outcome).unwrap(),
        &stable_json_bytes(package).unwrap(),
    )
}

struct NativeFixtureMembers<'a>(&'a BTreeMap<String, StateBytes>);

impl FacetMemberSource for NativeFixtureMembers<'_> {
    fn read_member(&self, path: &str) -> FacetResult<StateBytes> {
        self.0
            .get(path)
            .cloned()
            .ok_or_else(|| FacetRefusal::InvalidStructure {
                detail: format!("missing native fixture member `{path}`"),
            })
    }
}

fn native_fixture_closure(export: &ArtifactFacetExport, root: &str) -> NativePackageClosure {
    validate_selected_native_closure(&export.graph, root, &NativeFixtureMembers(&export.members))
        .expect("native scientific closure validates after transport")
}
#[derive(Default)]
struct CallState {
    calls: Mutex<Vec<(Phase, NodeId)>>,
    scoped_calls: Mutex<Vec<(Phase, NodeId, Option<FoldId>)>>,
    observed_resources: Mutex<Vec<Option<TrainingResourceLimits>>>,
    fit_counts: Mutex<BTreeMap<VariantId, usize>>,
    next_handle: AtomicU64,
    preferred: Mutex<Option<VariantId>>,
    divergent_rerun: Mutex<bool>,
    invalid_refit_output: Mutex<bool>,
    artifact_only_refit: Mutex<bool>,
    score_auxiliary: Mutex<bool>,
    emit_extra_fit_cv_partitions: Mutex<bool>,
    emit_explicit_model_ports: Mutex<bool>,
    predict_sample_ids: Mutex<Option<Vec<SampleId>>>,
    refit_sample_ids: Mutex<Option<Vec<SampleId>>>,
    scoped_validation_samples: Mutex<BTreeMap<FoldId, Vec<SampleId>>>,
    observed_model_patch_values: Mutex<Vec<Option<serde_json::Value>>>,
}

fn methods_runtime() -> MethodsRuntime {
    let library_path = std::env::var_os("NIRS4ALL_METHODS_LIB")
        .expect("methods native tests require an explicit NIRS4ALL_METHODS_LIB");
    MethodsRuntime::configure(library_path).expect("configure explicit Methods test runtime")
}

impl CallState {
    fn count(&self, phase: Phase, node: &str) -> usize {
        self.calls
            .lock()
            .unwrap()
            .iter()
            .filter(|(actual_phase, actual_node)| {
                *actual_phase == phase && actual_node.as_str() == node
            })
            .count()
    }

    fn total(&self) -> usize {
        self.calls.lock().unwrap().len()
    }

    fn handle(&self) -> u64 {
        self.next_handle.fetch_add(1, Ordering::SeqCst) + 1
    }
}

struct SharedMethodsPlsController(Arc<MethodsPlsController>);

impl RuntimeController for SharedMethodsPlsController {
    fn controller_id(&self) -> &ControllerId {
        self.0.controller_id()
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        self.0.invoke(task)
    }

    fn export_artifact_payload(&self, artifact_id: &ArtifactId) -> Result<Option<StateBytes>> {
        self.0.export_artifact_payload(artifact_id)
    }

    fn hydrate_artifact_payload(
        &self,
        request: &ArtifactMaterializationRequest,
        payload: &StateBytes,
    ) -> Result<HandleRef> {
        self.0.hydrate_artifact_payload(request, payload)
    }

    fn release_hydrated_artifact_payload(&self, handle: &HandleRef) -> Result<()> {
        self.0.release_hydrated_artifact_payload(handle)
    }

    fn invoke_with_data_provider(
        &self,
        task: &NodeTask,
        provider: &dyn RuntimeDataProvider,
    ) -> Result<NodeResult> {
        self.0.invoke_with_data_provider(task, provider)
    }
}

struct AttestedProvider {
    identity: Option<TrainingDataIdentity>,
    relations: SampleRelationSet,
    contradictory_relations: Option<SampleRelationSet>,
    omit_relations: bool,
    next_handle: AtomicU64,
    methods_pls_enabled: bool,
    /// Provider-owned numerical source.  Deliberately keyed by the signed
    /// sample identity instead of deriving values from a sample-id spelling.
    methods_rows: BTreeMap<SampleId, [f64; 4]>,
    methods_pls_feature_count: usize,
    /// Variant-attested OOF target offsets for the native-HPO test operation.
    /// The scheduler still computes the report from real Methods PLS
    /// predictions; this provider only supplies the selected validation labels.
    methods_hpo_oof_target_offsets: BTreeMap<i64, f64>,
    /// A real provider-boundary refusal keyed by the scheduler-attested HPO
    /// variant identity. It qualifies failed-trial/resume paths without
    /// relying on obsolete model-rank errors or fabricating optimizer states.
    fail_methods_hpo_trial_id: Option<i64>,
    /// Samples whose target is a masked placeholder with this value.
    masked_targets: BTreeMap<SampleId, f64>,
}

impl RuntimeDataProvider for AttestedProvider {
    fn materialize(&self, _request: &DataMaterializationRequest) -> Result<HandleRef> {
        Ok(self.handle(HandleKind::Data))
    }

    fn make_view(&self, _request: &DataViewRequest) -> Result<HandleRef> {
        Ok(self.handle(HandleKind::DataView))
    }

    fn training_data_identity(
        &self,
        _binding: &DataBinding,
    ) -> Result<Option<TrainingDataIdentity>> {
        Ok(self.identity.clone())
    }

    fn coordinator_relations(&self, _binding: &DataBinding) -> Result<Option<SampleRelationSet>> {
        if self.omit_relations {
            return Ok(None);
        }
        Ok(Some(
            self.contradictory_relations
                .clone()
                .unwrap_or_else(|| self.relations.clone()),
        ))
    }

    fn numeric_view_capability(&self) -> Result<()> {
        if self.methods_pls_enabled {
            Ok(())
        } else {
            Err(DagMlError::RuntimeValidation(
                "test provider intentionally has no portable Methods PLS view".to_string(),
            ))
        }
    }

    fn numeric_view(&self, request: &NumericViewRequest) -> Result<NumericViewData> {
        self.numeric_view_capability()?;
        if self.fail_methods_hpo_trial_id.is_some_and(|trial_id| {
            request
                .variant_id
                .as_ref()
                .is_some_and(|variant| variant.as_str() == format!("hpo:trial:{trial_id}"))
        }) {
            return Err(DagMlError::RuntimeValidation(format!(
                "test provider refused attested Methods HPO variant `{}`",
                request.variant_id.as_ref().expect("checked above")
            )));
        }
        let hpo_target_offset = request.variant_id.as_ref().and_then(|variant| {
            variant
                .as_str()
                .strip_prefix("hpo:trial:")
                .and_then(|trial_id| trial_id.parse::<i64>().ok())
                .and_then(|trial_id| self.methods_hpo_oof_target_offsets.get(&trial_id))
                .copied()
        });
        let rows = |view: &DataProviderViewSpec,
                    include_targets: bool,
                    prediction_targets: bool|
         -> Result<NumericView> {
            // Replay PREDICT deliberately delegates the new cohort to the
            // provider, so it has no training-fold sample-id list.  This
            // fixture treats an absent Predict view selection as its current
            // attested cohort in stable identity order.
            let sample_ids = view
                .sample_ids
                .clone()
                .unwrap_or_else(|| self.methods_rows.keys().cloned().collect::<Vec<SampleId>>());
            let mut x = Vec::with_capacity(sample_ids.len() * self.methods_pls_feature_count);
            let mut y = Vec::with_capacity(sample_ids.len());
            let mut observed = Vec::with_capacity(sample_ids.len());
            for sample_id in &sample_ids {
                let row = self.methods_rows.get(sample_id).ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "portable Methods PLS provider has no attested numerical row for `{sample_id}`"
                    ))
                })?;
                // These values are provider-owned source rows.  DAG-ML only
                // supplies the scheduler-selected identity view.
                x.extend_from_slice(&row[..self.methods_pls_feature_count]);
                if let Some(placeholder) = self
                    .masked_targets
                    .get(sample_id)
                    .filter(|_| include_targets)
                {
                    y.push(*placeholder);
                    observed.push(false);
                } else if include_targets {
                    observed.push(true);
                    y.push(match hpo_target_offset {
                        // A small non-constant native fit target keeps Methods
                        // PLS numerically well-posed. The provider then
                        // supplies an attested validation target offset for
                        // this HPO variant, and DAG-ML's ordinary RMSE
                        // collector emits the score delivered to native Median.
                        Some(offset) if request.phase == Phase::FitCv => {
                            let baseline = row[0] * 1e-3;
                            if prediction_targets {
                                baseline + offset
                            } else {
                                baseline
                            }
                        }
                        _ => row[3],
                    });
                }
            }
            let row_count = sample_ids.len();
            Ok(NumericView {
                y_validity_masks: observed
                    .contains(&false)
                    .then(|| observed.iter().map(|&value| vec![value]).collect()),
                sample_ids,
                x: NumericMatrix {
                    values: x,
                    rows: row_count,
                    cols: self.methods_pls_feature_count,
                },
                y: include_targets.then_some(NumericMatrix {
                    values: y,
                    rows: row_count,
                    cols: 1,
                }),
                target_names: vec!["protein".to_string()],
            })
        };
        Ok(NumericViewData {
            fit: rows(&request.fit_view, request.phase != Phase::Predict, false)?,
            prediction: request
                .prediction_view
                .as_ref()
                .map(|view| rows(view, true, true))
                .transpose()?,
        })
    }
}

impl AttestedProvider {
    fn handle(&self, kind: HandleKind) -> HandleRef {
        HandleRef {
            handle: self.next_handle.fetch_add(1, Ordering::SeqCst) + 1,
            kind,
            owner_controller: ControllerId::new("controller:data.provider").unwrap(),
        }
    }
}

struct TrainingController {
    id: ControllerId,
    state: Arc<CallState>,
    emits_predictions: bool,
    emits_artifact: bool,
    prediction_name: String,
}

impl RuntimeController for TrainingController {
    fn admit_training_request(
        &self,
        plan: &mut ExecutionPlan,
        request: &TrainingRequest,
    ) -> Result<BTreeSet<NodeId>> {
        let mut consumed = BTreeSet::new();
        for patch in &request.parameter_patches {
            if patch.namespace == ParameterNamespace::Fit && patch.path == ["fit_bias"] {
                let node = plan.node_plans.get_mut(&patch.node_id).unwrap();
                if node.controller_id == self.id {
                    node.params
                        .insert("patched_bias".into(), patch.value.clone());
                    node.params_fingerprint = legacy_serde_fingerprint(&node.params);
                    consumed.insert(patch.node_id.clone());
                }
            }
        }
        Ok(consumed)
    }

    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        self.state
            .observed_resources
            .lock()
            .unwrap()
            .push(task.resources.clone());
        self.state
            .calls
            .lock()
            .unwrap()
            .push((task.phase, task.node_plan.node_id.clone()));
        self.state.scoped_calls.lock().unwrap().push((
            task.phase,
            task.node_plan.node_id.clone(),
            task.fold_id.clone(),
        ));
        let is_model = task.node_plan.node_id.as_str() == "model:base";
        if is_model {
            self.state
                .observed_model_patch_values
                .lock()
                .unwrap()
                .push(task.node_plan.params.get("patched_bias").cloned());
        }
        let scoped_samples = task.fold_id.as_ref().and_then(|fold| {
            self.state
                .scoped_validation_samples
                .lock()
                .unwrap()
                .get(fold)
                .cloned()
        });
        let sample_ids =
            scoped_samples.unwrap_or_else(|| match task.fold_id.as_ref().map(FoldId::as_str) {
                Some("fold:0") => vec![sample("sample:1"), sample("sample:2")],
                Some("fold:1") => vec![sample("sample:3"), sample("sample:4")],
                None if task.phase == Phase::Refit => self
                    .state
                    .refit_sample_ids
                    .lock()
                    .unwrap()
                    .clone()
                    .unwrap_or_else(|| {
                        (1..=4)
                            .map(|index| sample(&format!("sample:{index}")))
                            .collect()
                    }),
                None if task.phase == Phase::Predict => self
                    .state
                    .predict_sample_ids
                    .lock()
                    .unwrap()
                    .clone()
                    .unwrap_or_else(|| {
                        (1..=4)
                            .map(|index| sample(&format!("sample:{index}")))
                            .collect()
                    }),
                _ => (1..=4)
                    .map(|index| sample(&format!("sample:{index}")))
                    .collect(),
            });

        let mut value = 0.0;
        if is_model && task.phase == Phase::FitCv {
            let variant = task.variant_id.clone().expect("campaign task variant");
            let preferred = self.state.preferred.lock().unwrap().clone().unwrap();
            let ordinal = {
                let mut counts = self.state.fit_counts.lock().unwrap();
                let count = counts.entry(variant.clone()).or_default();
                let ordinal = *count;
                *count += 1;
                ordinal
            };
            value = if variant == preferred { 0.0 } else { 5.0 };
            if variant == preferred && ordinal >= 2 && *self.state.divergent_rerun.lock().unwrap() {
                value = 1.0;
            }
        } else if self.emits_predictions
            && task.phase == Phase::FitCv
            && *self.state.score_auxiliary.lock().unwrap()
        {
            let preferred = self.state.preferred.lock().unwrap().clone().unwrap();
            value = if task.variant_id.as_ref() == Some(&preferred) {
                5.0
            } else {
                0.0
            };
        }

        let partition = if matches!(task.phase, Phase::Refit | Phase::Predict) {
            PredictionPartition::Final
        } else {
            PredictionPartition::Validation
        };
        let prediction_target = if task.phase == Phase::Refit
            && *self.state.invalid_refit_output.lock().unwrap()
            && is_model
        {
            "wrong"
        } else {
            &self.prediction_name
        };
        let explicit_model_ports =
            is_model && *self.state.emit_explicit_model_ports.lock().unwrap();
        let mut predictions = if self.emits_predictions
            && matches!(task.phase, Phase::FitCv | Phase::Refit | Phase::Predict)
        {
            vec![PredictionBlock {
                prediction_id: Some(format!(
                    "prediction:{}:{}:{}",
                    task.node_plan.node_id,
                    task.phase.as_str(),
                    task.fold_id.as_ref().map(FoldId::as_str).unwrap_or("full")
                )),
                producer_node: task.node_plan.node_id.clone(),
                producer_port: explicit_model_ports.then(|| "oof".to_string()),
                partition,
                fold_id: if task.phase == Phase::FitCv {
                    task.fold_id.clone()
                } else {
                    None
                },
                sample_ids: sample_ids.clone(),
                values: sample_ids.iter().map(|_| vec![value]).collect(),
                target_names: vec![prediction_target.to_string()],
            }]
        } else {
            Vec::new()
        };
        if explicit_model_ports && !predictions.is_empty() {
            let mut sibling = predictions
                .first()
                .expect("explicit model port controller emits the primary prediction")
                .clone();
            sibling.prediction_id = sibling
                .prediction_id
                .as_ref()
                .map(|id| format!("{id}:probability"));
            sibling.producer_port = Some("probability".to_string());
            sibling.values = sibling
                .values
                .iter()
                .map(|row| row.iter().map(|value| value + 100.0).collect())
                .collect();
            predictions.push(sibling);
        }
        if is_model && task.phase == Phase::Refit && *self.state.artifact_only_refit.lock().unwrap()
        {
            predictions.clear();
        }
        if self.emits_predictions
            && task.phase == Phase::FitCv
            && *self.state.emit_extra_fit_cv_partitions.lock().unwrap()
        {
            let validation = predictions
                .first()
                .expect("FIT_CV prediction controller emits Validation")
                .clone();
            let train_sample_ids = task
                .data_views
                .get("data:x")
                .and_then(|view| view.sample_ids.clone())
                .expect("FIT_CV train block uses its attested fold-train view");
            let train_values = vec![vec![value]; train_sample_ids.len()];
            predictions.extend([
                PredictionBlock {
                    prediction_id: Some(format!(
                        "prediction:{}:FIT_CV:train:{}",
                        task.node_plan.node_id,
                        task.fold_id.as_ref().map(FoldId::as_str).unwrap_or("full")
                    )),
                    partition: PredictionPartition::Train,
                    sample_ids: train_sample_ids,
                    values: train_values,
                    ..validation.clone()
                },
                PredictionBlock {
                    prediction_id: Some(format!(
                        "prediction:{}:FIT_CV:final:{}",
                        task.node_plan.node_id,
                        task.fold_id.as_ref().map(FoldId::as_str).unwrap_or("full")
                    )),
                    partition: PredictionPartition::Final,
                    ..validation
                },
            ]);
        }
        let explanations = if is_model && task.phase == Phase::Explain {
            vec![ExplanationBlock {
                producer_node: task.node_plan.node_id.clone(),
                producer_port: explicit_model_ports.then(|| "oof".to_string()),
                method: "fixture_explain".to_string(),
                target_name: Some(self.prediction_name.clone()),
                payload: serde_json::json!({"importance": 1.0}),
            }]
        } else {
            Vec::new()
        };
        let score_this_producer =
            is_model || (self.emits_predictions && *self.state.score_auxiliary.lock().unwrap());
        let regression_targets = if score_this_producer && task.phase == Phase::FitCv {
            vec![RegressionTargetBlock {
                validity_masks: None,
                level: PredictionLevel::Sample,
                unit_ids: sample_ids
                    .iter()
                    .cloned()
                    .map(PredictionUnitId::Sample)
                    .collect(),
                values: sample_ids.iter().map(|_| vec![0.0]).collect(),
                target_names: vec![self.prediction_name.clone()],
            }]
        } else {
            Vec::new()
        };
        let artifacts = if self.emits_artifact && task.phase == Phase::Refit {
            vec![ArtifactRef {
                id: ArtifactId::new(format!("artifact:{}:refit", task.node_plan.node_id)).unwrap(),
                kind: "test_model".to_string(),
                controller_id: self.id.clone(),
                backend: None,
                uri: None,
                content_fingerprint: None,
                size_bytes: Some(8),
                plugin: None,
                plugin_version: None,
                abi_major: None,
                abi_min_minor: None,
                native_predictor_descriptor: None,
                native_estimator_descriptor: None,
            }]
        } else {
            Vec::new()
        };
        let artifact_handles = artifacts
            .iter()
            .map(|artifact| {
                (
                    artifact.id.clone(),
                    HandleRef {
                        handle: self.state.handle(),
                        kind: HandleKind::Artifact,
                        owner_controller: self.id.clone(),
                    },
                )
            })
            .collect();
        let output_port = if is_model { "oof" } else { "x_out" };
        Ok(NodeResult {
            schema_version: None,
            classification_probabilities: Vec::new(),
            consumed_data_views: std::collections::BTreeMap::new(),
            node_id: task.node_plan.node_id.clone(),
            outputs: BTreeMap::from([(
                output_port.to_string(),
                HandleRef {
                    handle: self.state.handle(),
                    kind: if is_model {
                        HandleKind::Prediction
                    } else {
                        HandleKind::Data
                    },
                    owner_controller: self.id.clone(),
                },
            )]),
            predictions,
            observation_predictions: Vec::new(),
            aggregated_predictions: Vec::new(),
            explanations,
            shape_deltas: Vec::new(),
            artifacts: artifacts.clone(),
            artifact_handles,
            fit_influence_diagnostics: Vec::new(),
            regression_targets,
            procedure_results: Vec::new(),
            operator_elapsed_ns: None,
            rows_without_prediction: Default::default(),
            lineage: LineageRecord {
                record_id: LineageId::new(format!(
                    "lineage:{}:{}:{}:{}",
                    task.node_plan.node_id,
                    task.phase.as_str(),
                    task.variant_id
                        .as_ref()
                        .map(VariantId::as_str)
                        .unwrap_or("base"),
                    task.fold_id.as_ref().map(FoldId::as_str).unwrap_or("full")
                ))
                .unwrap(),
                run_id: task.run_id.clone(),
                node_id: task.node_plan.node_id.clone(),
                phase: task.phase,
                controller_id: self.id.clone(),
                controller_version: task.node_plan.controller_version.clone(),
                variant_id: task.variant_id.clone(),
                fold_id: task.fold_id.clone(),
                branch_path: task.branch_path.clone(),
                input_lineage: Vec::new(),
                artifact_refs: artifacts,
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

struct Fixture {
    request: TrainingRequest,
    relations: SampleRelationSet,
    influence: TrainingInfluenceManifest,
    preferred: VariantId,
}

fn fixture(refit: bool, stacking: bool) -> Fixture {
    let graph: GraphSpec =
        serde_json::from_str(include_str!("fixtures/methods/package/minimal_graph.json")).unwrap();
    let mut campaign: CampaignSpec = serde_json::from_str(include_str!(
        "fixtures/methods/package/campaign_oof_generation.json"
    ))
    .unwrap();
    let mut controller_manifests: Vec<ControllerManifest> = serde_json::from_str(include_str!(
        "fixtures/methods/package/controller_manifests.json"
    ))
    .unwrap();
    controller_manifests.sort_by(|left, right| left.controller_id.cmp(&right.controller_id));
    let relations = relations();
    let relation_fingerprint = relations.fingerprint().unwrap();
    for bindings in campaign.data_bindings.values_mut() {
        for binding in bindings {
            binding.relation_fingerprint = Some(relation_fingerprint.clone());
        }
    }
    let mut data_identities = campaign
        .data_bindings
        .values()
        .flatten()
        .map(|binding| {
            let mut identity = TrainingDataIdentity {
                requirement_key: data_binding_requirement_key(
                    &binding.node_id,
                    &binding.input_name,
                ),
                schema_fingerprint: binding.schema_fingerprint.clone(),
                plan_fingerprint: binding.plan_fingerprint.clone(),
                relation_fingerprint: relation_fingerprint.clone(),
                data_content_fingerprint: "a".repeat(64),
                target_content_fingerprint: "b".repeat(64),
                identity_fingerprint: "0".repeat(64),
            };
            identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
            identity
        })
        .collect::<Vec<_>>();
    data_identities.sort_by(|left, right| left.requirement_key.cmp(&right.requirement_key));
    let options: TrainingOptions = serde_json::from_value(serde_json::json!({
        "refit": refit,
        "refit_strategy": if refit { serde_json::json!("refit_one") } else { serde_json::Value::Null },
        "seed": 12345,
        "selection": {
            "id": "selection:rmse",
            "metric": {"name": "rmse", "objective": "minimize"},
            "require_finite": true
        },
        "selection_output_id": "output:prediction",
        "outputs": [{
            "output_id": "output:prediction",
            "node_id": "model:base",
            "prediction_level": "sample",
            "unit_level": "physical_sample",
            "prediction_kind": "regression_point",
            "target_names": ["protein"],
            "target_units": ["percent"],
            "class_labels": [[]],
            "output_order": "target_order",
            "target_space": "raw"
        }],
        "scheduler": {"kind": "sequential", "backend": null, "workers": 1},
        "resources": {"cpu_threads": 1, "memory_bytes": null, "gpu_devices": [], "wall_time_ms": null},
        "artifacts": {"cv_artifacts": "discard", "prediction_caches": "retain", "fitted_artifacts": "allow_host_sidecar"}
    }))
    .unwrap();
    let mut request = TrainingRequest {
        schema_version: TRAINING_REQUEST_SCHEMA_VERSION,
        request_id: "training:package.synthetic".to_string(),
        plan_id: "plan:training.package.synthetic".to_string(),
        graph,
        campaign,
        controller_manifests,
        data_identities,
        parameter_patches: Vec::new(),
        patch_policies: Vec::new(),
        influence_requirements: Vec::new(),
        training_losses: Vec::new(),
        options,
        request_fingerprint: "0".repeat(64),
    };
    request.options.refit = refit;
    request.options.refit_strategy = refit.then_some(RefitStrategy::RefitOne);
    request.options.selection.required_metric_level = Some(PredictionLevel::Sample);
    request.options.selection.evaluation_scope = Some(EvaluationScope::Oof);
    request.options.resources.memory_bytes = None;
    request.options.resources.wall_time_ms = None;
    request.options.artifacts.cv_artifacts = CvArtifactRetention::Discard;
    request.options.artifacts.fitted_artifacts = FittedArtifactMode::AllowHostSidecar;
    for dimension in &mut request.campaign.generation.dimensions {
        if dimension.name == "model_family" {
            for (index, choice) in dimension.choices.iter_mut().enumerate() {
                choice.param_overrides = vec![GenerationParamOverride {
                    node_id: node("model:base"),
                    params: BTreeMap::from([(
                        "n_estimators".to_string(),
                        serde_json::json!(10 + index),
                    )]),
                }];
            }
        }
    }
    if stacking {
        add_stacking_edge(&mut request);
    }
    resign_request(&mut request);
    let projection = request.project().unwrap();
    let preferred = projection.plan.variants[0].variant_id.clone();
    let influence = influence_manifest(&request, &projection, &relations);
    Fixture {
        request,
        relations,
        influence,
        preferred,
    }
}

fn add_stacking_edge(request: &mut TrainingRequest) {
    let prediction_port = PortSpec {
        name: "oof_aux".to_string(),
        kind: PortKind::Prediction,
        representation: None,
        cardinality: PortCardinality::One,
        unit_level: None,
        alignment_key: None,
        target_level: None,
        description: String::new(),
    };
    let input_port = PortSpec {
        name: "meta".to_string(),
        ..prediction_port.clone()
    };
    request
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id.as_str() == "transform:snv")
        .unwrap()
        .ports
        .outputs
        .push(prediction_port.clone());
    request
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id.as_str() == "model:base")
        .unwrap()
        .ports
        .inputs
        .push(input_port.clone());
    request.graph.edges.push(EdgeSpec {
        source: PortRef {
            node_id: node("transform:snv"),
            port_name: "oof_aux".to_string(),
        },
        target: PortRef {
            node_id: node("model:base"),
            port_name: "meta".to_string(),
        },
        contract: EdgeContract {
            requires_oof: true,
            requires_fold_alignment: true,
            ..EdgeContract::new(PortKind::Prediction, None)
        },
    });
    let transform = request
        .controller_manifests
        .iter_mut()
        .find(|manifest| manifest.controller_id.as_str() == "controller:transform.mock")
        .unwrap();
    transform.output_ports.push(prediction_port);
    transform
        .capabilities
        .insert(ControllerCapability::EmitsPredictions);
    let model = request
        .controller_manifests
        .iter_mut()
        .find(|manifest| manifest.controller_id.as_str() == "controller:model.mock")
        .unwrap();
    model.input_ports.push(input_port);
}

fn add_portable_methods_hpo(fixture: &mut Fixture) {
    fixture.request.campaign.generation.dimensions.clear();
    fixture.request.campaign.generation.strategy = GenerationStrategy::None;
    fixture
        .request
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id.as_str() == "model:base")
        .unwrap()
        .operator = Some(serde_json::json!("pls"));
    // This fixture switches a mock forest controller to the production PLS
    // controller. Do not retain the forest's n_estimators parameter: the
    // native PLS descriptor rightly rejects parameters from another model.
    fixture
        .request
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id.as_str() == "model:base")
        .unwrap()
        .params = BTreeMap::from([("n_components".to_string(), serde_json::json!(1))]);
    fixture.request.campaign.metadata.insert(
        "native_hpo_operation".to_string(),
        serde_json::json!({
            "operation_id": "hpo:methods",
            "study": {
                "controller_id": "controller:tuner.methods",
                "study_id": "study:training.test",
                "backend_abi": "libn4m:dev-debug",
                "search_space": {
                    "parameters": [{
                        "kind": "int",
                        "name": "n_components",
                        "low": 1,
                        "high": 3,
                        "step": 1,
                        "log": false
                    }]
                },
                "optimizer": {
                    "sampler": "random",
                    "pruner": "none",
                    "direction": "minimize",
                    "metric": "rmse",
                    "seed": 7,
                    "n_startup_trials": 0,
                    "max_resource": 0,
                    "reduction_factor": 0
                }
            },
            "trials": 2,
            "target_node_id": "model:base",
            "parameter_paths": {"n_components": "n_components"}
        }),
    );
    let mut tuner_manifest = fixture
        .request
        .controller_manifests
        .iter()
        .find(|manifest| manifest.controller_id.as_str() == "controller:model.mock")
        .unwrap()
        .clone();
    tuner_manifest.controller_id = ControllerId::new("controller:tuner.methods").unwrap();
    tuner_manifest.operator_kind = NodeKind::Tuner;
    tuner_manifest.input_ports.clear();
    tuner_manifest.output_ports.clear();
    fixture.request.controller_manifests.push(tuner_manifest);
    let model = fixture
        .request
        .controller_manifests
        .iter_mut()
        .find(|manifest| manifest.controller_id.as_str() == "controller:model.mock")
        .unwrap();
    model.controller_id = ControllerId::new(METHODS_PLS_CONTROLLER_ID).unwrap();
    model.controller_version = "libn4m-2.2".to_string();
    // This is a controller-declared Archive/Package V3 capability, not an
    // implication of merely supporting the scheduler REFIT phase.  The test
    // fixture uses the production N4MM controller, which is portable across
    // a fresh process and can therefore honestly opt in.
    model
        .capabilities
        .insert(ControllerCapability::SupportsPortableFullRefit);
    rebuild(fixture);
    fixture.preferred = VariantId::new("hpo:trial:0").unwrap();
}

fn use_studio_pls_regression_v1_params(fixture: &mut Fixture) {
    let params = serde_json::from_str(include_str!(
        "fixtures/methods/package/studio_pls_regression_v1_params.json"
    ))
    .unwrap();
    fixture
        .request
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id.as_str() == "model:base")
        .unwrap()
        .params = params;
    rebuild(fixture);
}

fn use_portable_methods_pipeline(fixture: &mut Fixture) {
    fixture.request.campaign.generation.dimensions.clear();
    fixture.request.campaign.generation.strategy = GenerationStrategy::None;
    fixture
        .request
        .campaign
        .shape_plans
        .remove(&node("transform:snv"));
    fixture
        .request
        .graph
        .nodes
        .retain(|node| node.id.as_str() == "model:base");
    fixture.request.graph.edges.clear();
    let model_node = fixture.request.graph.nodes.first_mut().unwrap();
    model_node.operator = Some(serde_json::json!("pls"));
    model_node.seed_label = None;
    model_node.params = BTreeMap::from([
        ("n_components".to_string(), serde_json::json!(1)),
        (
            "pipeline".to_string(),
            serde_json::json!({
                "schema_version": 1,
                "pipeline_type": "n4m.snv_savgol_smooth.v1",
                "savgol_window": 3,
                "savgol_poly_degree": 2
            }),
        ),
    ]);
    fixture
        .request
        .controller_manifests
        .retain(|manifest| manifest.operator_kind == NodeKind::Model);
    let model = fixture.request.controller_manifests.first_mut().unwrap();
    model.controller_id = ControllerId::new(METHODS_PLS_CONTROLLER_ID).unwrap();
    model.controller_version = "libn4m-2.5".to_string();
    model
        .capabilities
        .insert(ControllerCapability::SupportsPortableFullRefit);
    rebuild(fixture);
}

/// HPO is a scheduler campaign operation, so tests alter its explicit
/// descriptor rather than reintroducing a control-only graph node.
fn methods_hpo_descriptor_mut(fixture: &mut Fixture) -> &mut serde_json::Value {
    fixture
        .request
        .campaign
        .metadata
        .get_mut("native_hpo_operation")
        .expect("portable Methods HPO fixture has its campaign operation")
}

/// Use two ordinary four-row training folds with three provider-owned feature
/// columns. That makes all V1 `n_components=1..=3` candidates genuinely
/// evaluable; the alternating third feature is intentionally out-of-fold
/// hostile, making component 3 the deterministic bad Median candidate.
fn give_methods_hpo_four_train_rows(fixture: &mut Fixture) {
    let fold_set = fixture
        .request
        .campaign
        .split_invocation
        .as_mut()
        .unwrap()
        .fold_set
        .as_mut()
        .unwrap();
    fold_set.sample_ids = (1..=8)
        .map(|index| sample(&format!("sample:{index}")))
        .collect();
    fold_set.folds = vec![
        FoldAssignment {
            fold_id: FoldId::new("fold:0").unwrap(),
            train_sample_ids: vec![
                sample("sample:5"),
                sample("sample:6"),
                sample("sample:7"),
                sample("sample:8"),
            ],
            validation_sample_ids: vec![
                sample("sample:1"),
                sample("sample:2"),
                sample("sample:3"),
                sample("sample:4"),
            ],
            metadata: BTreeMap::new(),
        },
        FoldAssignment {
            fold_id: FoldId::new("fold:1").unwrap(),
            train_sample_ids: vec![
                sample("sample:1"),
                sample("sample:2"),
                sample("sample:3"),
                sample("sample:4"),
            ],
            validation_sample_ids: vec![
                sample("sample:5"),
                sample("sample:6"),
                sample("sample:7"),
                sample("sample:8"),
            ],
            metadata: BTreeMap::new(),
        },
    ];
    for index in 5..=8 {
        fixture.relations.records.push(SampleRelation::new(
            ObservationId::new(format!("observation:{index}")).unwrap(),
            sample(&format!("sample:{index}")),
        ));
    }
    let relation_fingerprint = fixture.relations.fingerprint().unwrap();
    for bindings in fixture.request.campaign.data_bindings.values_mut() {
        for binding in bindings {
            binding.relation_fingerprint = Some(relation_fingerprint.clone());
        }
    }
    for identity in &mut fixture.request.data_identities {
        identity.relation_fingerprint = relation_fingerprint.clone();
        identity.identity_fingerprint = "0".repeat(64);
        identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
    }
}

fn give_methods_hpo_seeded_three_fold_rows(fixture: &mut Fixture) {
    give_methods_hpo_four_train_rows(fixture);
    let fold_set = fixture
        .request
        .campaign
        .split_invocation
        .as_mut()
        .unwrap()
        .fold_set
        .as_mut()
        .unwrap();
    let fold_set_id = fold_set.id.clone();
    let sample_ids = fold_set.sample_ids.clone();
    *fold_set = KFoldSpec {
        n_splits: 3,
        shuffle: true,
        seed: Some(9),
    }
    .split(fold_set_id, &sample_ids)
    .unwrap();
}

/// Configure a fully attested, deterministic OOF scoring provider for native
/// HPO. The provider returns fit/validation target blocks; Methods PLS still
/// predicts them, DAG-ML still calculates the OOF RMSE report, and libn4m
/// alone makes the Median pruning decision. No optimizer status or score is
/// injected into the tuner session.
fn configure_deterministic_hpo_oof_provider(provider: &mut AttestedProvider) {
    provider.methods_pls_feature_count = 3;
    provider.methods_hpo_oof_target_offsets = BTreeMap::from([
        // Native TPE seed 51 asks components 2, 1, then 3. The true
        // provider-generated OOF RMSEs make 3 worse than the completed peer
        // median, so `report_intermediate` terminalizes it as PRUNED.
        (0, 0.25),
        (1, 0.5),
        (2, 10.0),
    ]);
}

fn run(
    fixture: &Fixture,
    state: Arc<CallState>,
    provider: &AttestedProvider,
    store: &mut InMemoryArtifactStore,
) -> Result<TrainingOutcome> {
    run_custom(
        fixture,
        state,
        provider,
        store,
        "outcome:test.native",
        BTreeMap::from([("test".to_string(), serde_json::json!(true))]),
        true,
    )
}

fn run_custom(
    fixture: &Fixture,
    state: Arc<CallState>,
    provider: &AttestedProvider,
    store: &mut InMemoryArtifactStore,
    outcome_id: &str,
    diagnostics: BTreeMap<String, serde_json::Value>,
    complete_controllers: bool,
) -> Result<TrainingOutcome> {
    *state.preferred.lock().unwrap() = Some(fixture.preferred.clone());
    let controllers = controllers(fixture, state, complete_controllers);
    execute_training(TrainingExecutionInput {
        request: &fixture.request,
        outcome_id: outcome_id.to_string(),
        run_id: RunId::new("run:test.native").unwrap(),
        bundle_id: BundleId::new("bundle:test.native").unwrap(),
        controllers: &controllers,
        data_provider: provider,
        relations: &fixture.relations,
        training_influence: &fixture.influence,
        artifact_store: store,
        warnings: Vec::new(),
        diagnostics,
    })
}

fn controllers(
    fixture: &Fixture,
    state: Arc<CallState>,
    complete: bool,
) -> RuntimeControllerRegistry {
    let transform_predictions = fixture
        .request
        .graph
        .edges
        .iter()
        .any(|edge| edge.contract.requires_oof);
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(TrainingController {
            id: ControllerId::new("controller:transform.mock").unwrap(),
            state: state.clone(),
            emits_predictions: transform_predictions,
            emits_artifact: false,
            prediction_name: "aux".to_string(),
        }))
        .unwrap();
    if complete
        && fixture
            .request
            .controller_manifests
            .iter()
            .any(|manifest| manifest.controller_id.as_str() == METHODS_NATIVE_REGRESSION_CONTROLLER)
    {
        controllers
            .register(Box::new(MethodsNativeRegressionController::new(
                methods_runtime(),
            )))
            .unwrap();
    } else if complete
        && fixture
            .request
            .controller_manifests
            .iter()
            .any(|manifest| manifest.controller_id.as_str() == METHODS_PLS_CONTROLLER_ID)
    {
        controllers
            .register(Box::new(MethodsPlsController::new(methods_runtime())))
            .unwrap();
    } else if complete {
        controllers
            .register(Box::new(TrainingController {
                id: ControllerId::new("controller:model.mock").unwrap(),
                state,
                emits_predictions: true,
                emits_artifact: true,
                prediction_name: "protein".to_string(),
            }))
            .unwrap();
    }
    if fixture
        .request
        .controller_manifests
        .iter()
        .any(|manifest| manifest.controller_id.as_str() == "controller:tuner.methods")
    {
        controllers
            .register(Box::new(MethodsHpoController::new(
                ControllerId::new("controller:tuner.methods").unwrap(),
                methods_runtime(),
            )))
            .unwrap();
    }
    controllers
}

fn use_native_pls_phase_profile(fixture: &mut Fixture, trials: Option<u32>) {
    use_portable_methods_pipeline(fixture);
    let params = BTreeMap::from([
        (
            "native_profile".into(),
            serde_json::json!(METHODS_PLS_ROLE_PROFILE),
        ),
        ("n_components".into(), serde_json::json!(1)),
        ("scale".into(), serde_json::json!(true)),
    ]);
    let contract = methods_pls_role_pipeline_contract(&params).unwrap();
    let model = fixture.request.graph.nodes.first_mut().unwrap();
    model.operator = Some(contract["operator"].clone());
    model.params = params;
    let manifest: ControllerManifest =
        serde_json::from_value(contract["manifest"].clone()).unwrap();
    fixture.request.controller_manifests = vec![manifest.clone()];
    if let Some(trials) = trials {
        let mut old = self::fixture(true, false);
        add_portable_methods_hpo(&mut old);
        let mut operation = methods_hpo_descriptor_mut(&mut old).clone();
        operation["schema_version"] = serde_json::json!(2);
        operation["native_profile"] = serde_json::json!(METHODS_PLS_ROLE_PROFILE);
        operation["trials"] = serde_json::json!(trials);
        operation["study"]["backend_abi"] = serde_json::json!("n4m-abi-2.14");
        operation["study"]["search_space"] = serde_json::json!({"parameters":[{"kind":"categorical","name":"scale","values":[false,true]}]});
        operation["parameter_paths"] = serde_json::json!({"scale":"scale"});
        fixture
            .request
            .campaign
            .metadata
            .insert("native_hpo_operation".into(), operation);
        let mut tuner = manifest;
        tuner.controller_id = ControllerId::new("controller:tuner.methods").unwrap();
        tuner.operator_kind = NodeKind::Tuner;
        tuner.input_ports.clear();
        tuner.output_ports.clear();
        fixture.request.controller_manifests.push(tuner);
    }
    rebuild(fixture);
}

#[test]
fn masked_placeholder_targets_never_reach_the_native_role_pipeline_fit() {
    if !crate::test_runtime::available() {
        return;
    }
    let mut fixture = fixture(true, false);
    use_native_pls_phase_profile(&mut fixture, None);
    give_methods_hpo_four_train_rows(&mut fixture);
    rebuild(&mut fixture);
    // One masked target per fold: only its placeholder value differs.
    let outcome = |placeholder: f64| {
        let mut provider = provider(&fixture);
        provider.masked_targets = BTreeMap::from([
            (sample("sample:2"), placeholder),
            (sample("sample:6"), placeholder),
        ]);
        let mut store = InMemoryArtifactStore::new();
        run(
            &fixture,
            Arc::new(CallState::default()),
            &provider,
            &mut store,
        )
        .unwrap()
    };
    let low = outcome(-1.0e6);
    let high = outcome(1.0e6);
    let predictions = |outcome: &TrainingOutcome| {
        outcome
            .oof_averages
            .iter()
            .map(|block| block.predictions.clone())
            .collect::<Vec<_>>()
    };
    assert!(!low.oof_averages.is_empty());
    // Masked rows are still transformed and predicted, but never fitted on.
    assert_eq!(predictions(&low), predictions(&high));
    assert_eq!(
        low.execution_bundle.raw_artifact_payloads, high.execution_bundle.raw_artifact_payloads,
        "the refit state must not depend on a masked placeholder target"
    );
}

#[test]
fn native_pls_fixed_phase_controls_validate_without_hpo_selection_influence() {
    if !crate::test_runtime::available() {
        return;
    }
    let mut fixture = fixture(true, false);
    use_native_pls_phase_profile(&mut fixture, None);
    fixture.request.parameter_patches = vec![
        ParameterPatch {
            schema_version: 1,
            node_id: node("model:base"),
            namespace: ParameterNamespace::Fit,
            path: vec!["refit_params".into()],
            value: serde_json::json!({"scale":true}),
        },
        ParameterPatch {
            schema_version: 1,
            node_id: node("model:base"),
            namespace: ParameterNamespace::Fit,
            path: vec!["train_params".into()],
            value: serde_json::json!({"scale":false}),
        },
    ];
    fixture.request.patch_policies = vec![NodePatchPolicy {
        node_id: node("model:base"),
        allowed_namespaces: BTreeSet::from([ParameterNamespace::Fit]),
    }];
    rebuild(&mut fixture);
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(
        &fixture,
        Arc::new(CallState::default()),
        &provider(&fixture),
        &mut store,
    )
    .unwrap();
    outcome.validate().unwrap();
    validate_methods_training_controls(&outcome).unwrap();
    assert!(outcome.native_hpo_resume_state.is_none());
    // Generic SELECT records selection influence even for a fixed recipe.
    // A Fit-only patch does not independently require an HPO attestation.
    let mut without_hpo = outcome.clone();
    without_hpo
        .training_influence
        .entries
        .retain(|entry| entry.kind != TrainingInfluenceKind::HpoSelection);
    without_hpo.training_influence.manifest_fingerprint = without_hpo
        .training_influence
        .compute_fingerprint()
        .unwrap();
    resign_outcome(&mut without_hpo);
    without_hpo.validate().unwrap();
    assert_eq!(outcome.parameter_patches, fixture.request.parameter_patches);
    let artifact = &outcome.execution_bundle.refit_artifacts[0].artifact;
    let inspected = inspect_methods_role_pipeline_params(
        &outcome.execution_bundle.raw_artifact_payloads[&artifact.id],
        &methods_runtime(),
    )
    .unwrap();
    assert_eq!(inspected["model_params"]["scale"], serde_json::json!(true));
    TrainingOutcome::from_json(&serde_json::to_string(&outcome).unwrap()).unwrap();
    let mut tampered = outcome;
    tampered
        .parameter_patches
        .iter_mut()
        .find(|p| p.path[0] == "train_params")
        .unwrap()
        .value["scale"] = serde_json::json!(true);
    resign_outcome(&mut tampered);
    assert!(validate_methods_training_controls(&tampered).is_err());
}

fn native_fold_hpo_fixture(trials: u32) -> Fixture {
    let mut fixture = fixture(true, false);
    use_native_pls_phase_profile(&mut fixture, Some(trials));
    give_methods_hpo_four_train_rows(&mut fixture);
    rebuild(&mut fixture);
    let outer = fixture.request.project().unwrap().plan.fold_set.unwrap();
    let spec = NestedCvSpec::KFold(KFoldSpec {
        n_splits: 2,
        shuffle: false,
        seed: None,
    });
    let inner = outer
        .folds
        .iter()
        .map(|fold| {
            (
                fold.fold_id.clone(),
                outer.nested_fold_set(&spec, fold).unwrap(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let mut refit = KFoldSpec {
        n_splits: 2,
        shuffle: false,
        seed: None,
    }
    .split("refit.inner", &outer.sample_ids)
    .unwrap();
    for fold in &mut refit.folds {
        fold.fold_id = FoldId::new(format!("refit.inner.{}", fold.fold_id)).unwrap();
    }
    let operation = methods_hpo_descriptor_mut(&mut fixture);
    operation["schema_version"] = serde_json::json!(3);
    operation["scope"] = serde_json::json!("fold");
    operation["inner_fold_sets"] = serde_json::to_value(inner).unwrap();
    operation["refit_inner_fold_set"] = serde_json::to_value(refit).unwrap();
    rebuild(&mut fixture);
    fixture
}

fn fold_hpo_witness_provider(fixture: &Fixture) -> AttestedProvider {
    let mut provider = provider(fixture);
    // Opposite target mechanisms in the two outer training scopes require
    // different scale choices; the feature buffers remain provider-owned.
    for (id, row) in &mut provider.methods_rows {
        let index = id
            .as_str()
            .strip_prefix("sample:")
            .unwrap()
            .parse::<usize>()
            .unwrap();
        row[3] = if index <= 4 { row[0] } else { row[1] };
    }
    provider
}

#[test]
fn native_fold_hpo_refuses_out_of_range_pls_search_before_fit() {
    if !crate::test_runtime::available() {
        return;
    }
    let mut fixture = native_fold_hpo_fixture(1);
    let operation = methods_hpo_descriptor_mut(&mut fixture);
    operation["study"]["search_space"] = serde_json::json!({"parameters":[{
        "kind":"int", "name":"n_components", "low":1, "high":4, "step":1, "log":false
    }]});
    operation["parameter_paths"] = serde_json::json!({"n_components":"n_components"});
    rebuild(&mut fixture);
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    let error = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("HPOv2 supports integer n_components=1..3"),
        "{error}"
    );
    assert_eq!(state.total(), 0);
    assert!(store.is_empty());
}

#[test]
fn native_fold_hpo_uses_distinct_outer_winners_and_independent_refit_raw() {
    if !crate::test_runtime::available() {
        return;
    }
    let fixture = native_fold_hpo_fixture(12);
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(
        &fixture,
        Arc::new(CallState::default()),
        &fold_hpo_witness_provider(&fixture),
        &mut store,
    )
    .unwrap();
    outcome.validate().unwrap();
    let state = outcome.native_fold_hpo_state.as_ref().unwrap();
    assert!(outcome.native_hpo_resume_state.is_none());
    assert_eq!(state.outer_scopes.len(), 2);
    assert_eq!(
        state.outer_scopes[0].winner_params["scale"],
        serde_json::json!(false)
    );
    assert_eq!(
        state.outer_scopes[1].winner_params["scale"],
        serde_json::json!(true)
    );
    assert_eq!(state.refit_scope.phase, Phase::Refit);
    assert_eq!(
        state.refit_scope.winner_variant_id,
        outcome.selected_variant_id
    );
    let study_ids = state
        .outer_scopes
        .iter()
        .chain(std::iter::once(&state.refit_scope))
        .map(|s| &s.resume_state.checkpoint.binding.study_id)
        .collect::<BTreeSet<_>>();
    assert_eq!(study_ids.len(), 3);
    let variants = state
        .outer_scopes
        .iter()
        .chain(std::iter::once(&state.refit_scope))
        .flat_map(|s| {
            s.resume_state
                .completed_proposals
                .iter()
                .map(|p| &p.variant.variant_id)
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(variants.len(), 36);
    for scope in &state.outer_scopes {
        let record = outcome
            .lineage
            .iter()
            .find(|r| {
                r.node_id == state.target_node_id
                    && r.phase == Phase::FitCv
                    && r.fold_id == scope.outer_fold_id
            })
            .unwrap();
        assert_eq!(record.params_fingerprint, scope.params_fingerprint);
        assert_eq!(
            record.variant_id.as_ref(),
            Some(&outcome.selected_variant_id)
        );
    }
    assert_eq!(outcome.execution_bundle.refit_artifacts.len(), 1);
    let artifact = &outcome.execution_bundle.refit_artifacts[0];
    let inspected = inspect_methods_role_pipeline_params(
        &outcome.execution_bundle.raw_artifact_payloads[&artifact.artifact.id],
        &methods_runtime(),
    )
    .unwrap();
    assert_eq!(
        inspected["model_params"]["scale"],
        state.refit_scope.winner_params["scale"]
    );
    TrainingOutcome::from_json(&serde_json::to_string(&outcome).unwrap()).unwrap();
    let mut tampered = outcome.clone();
    tampered
        .native_fold_hpo_state
        .as_mut()
        .unwrap()
        .outer_scopes[0]
        .params_fingerprint = "0".repeat(64);
    tampered.execution_bundle.native_fold_hpo_state = tampered.native_fold_hpo_state.clone();
    resign_outcome(&mut tampered);
    assert!(tampered.validate().is_err());
}

#[test]
fn native_fold_hpo_outer_validation_targets_cannot_choose_its_inner_winner() {
    if !crate::test_runtime::available() {
        return;
    }
    let fixture = native_fold_hpo_fixture(8);
    let execute = |provider: &AttestedProvider| {
        let mut store = InMemoryArtifactStore::new();
        run(
            &fixture,
            Arc::new(CallState::default()),
            provider,
            &mut store,
        )
        .unwrap()
    };
    let mut provider = fold_hpo_witness_provider(&fixture);
    let first = execute(&provider);
    for index in 1..=4 {
        provider
            .methods_rows
            .get_mut(&sample(&format!("sample:{index}")))
            .unwrap()[3] += 10000.0;
    }
    let second = execute(&provider);
    let a = &first.native_fold_hpo_state.as_ref().unwrap().outer_scopes[0];
    let b = &second.native_fold_hpo_state.as_ref().unwrap().outer_scopes[0];
    assert_eq!(a.winner_params, b.winner_params);
    assert_eq!(
        a.resume_state.completed_reports,
        b.resume_state.completed_reports
    );
    assert_ne!(first.score_set, second.score_set);
}

#[test]
fn native_fold_hpo_refit_override_changes_raw_recipe_without_changing_inner_selection() {
    if !crate::test_runtime::available() {
        return;
    }
    let mut fixture = native_fold_hpo_fixture(8);
    let execute = |fixture: &Fixture| {
        let mut store = InMemoryArtifactStore::new();
        run(
            fixture,
            Arc::new(CallState::default()),
            &fold_hpo_witness_provider(fixture),
            &mut store,
        )
        .unwrap()
    };
    let baseline = execute(&fixture);
    let winner = baseline
        .native_fold_hpo_state
        .as_ref()
        .unwrap()
        .refit_scope
        .winner_params["scale"]
        .as_bool()
        .unwrap();
    fixture.request.parameter_patches = vec![ParameterPatch {
        schema_version: 1,
        node_id: node("model:base"),
        namespace: ParameterNamespace::Fit,
        path: vec!["refit_params".into()],
        value: serde_json::json!({"scale":!winner}),
    }];
    fixture.request.patch_policies = vec![NodePatchPolicy {
        node_id: node("model:base"),
        allowed_namespaces: BTreeSet::from([ParameterNamespace::Fit]),
    }];
    rebuild(&mut fixture);
    let overridden = execute(&fixture);
    let state = overridden.native_fold_hpo_state.as_ref().unwrap();
    assert_eq!(
        state.refit_scope.winner_params["scale"],
        serde_json::json!(winner)
    );
    let artifact = &overridden.execution_bundle.refit_artifacts[0];
    assert_eq!(
        state.refit_scope.params_fingerprint,
        artifact.params_fingerprint
    );
    let inspected = inspect_methods_role_pipeline_params(
        &overridden.execution_bundle.raw_artifact_payloads[&artifact.artifact.id],
        &methods_runtime(),
    )
    .unwrap();
    assert_eq!(
        inspected["model_params"]["scale"],
        serde_json::json!(!winner)
    );
    overridden.validate().unwrap();
}

#[test]
fn native_fold_hpo_missing_root_target_is_a_contract_error_without_panicking() {
    if !crate::test_runtime::available() {
        return;
    }
    let fixture = native_fold_hpo_fixture(2);
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(
        &fixture,
        Arc::new(CallState::default()),
        &fold_hpo_witness_provider(&fixture),
        &mut store,
    )
    .unwrap();
    let mut package = outcome
        .to_portable_predictor_package(
            "predictor:fold.missing.target",
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .unwrap();
    let state = package
        .execution_bundle
        .native_fold_hpo_state
        .as_mut()
        .unwrap();
    state.target_node_id = node("model:absent");
    state
        .base_plan
        .campaign
        .metadata
        .get_mut("native_hpo_operation")
        .unwrap()["target_node_id"] = serde_json::json!("model:absent");
    state.base_plan.campaign_fingerprint = legacy_serde_fingerprint(&state.base_plan.campaign);
    state.provenance.selection.target_node_id = state.target_node_id.clone();
    // Re-seal immutable campaign authority and scoped plans, while each resume
    // ledger still names its real model. The missing root is a semantic error,
    // not a stale JSON fingerprint that can hide an unchecked map access.
    let campaign_fingerprint = |plan: &ExecutionPlan| {
        let mut campaign = plan.campaign.clone();
        let operation = campaign
            .metadata
            .get_mut("native_hpo_operation")
            .unwrap()
            .as_object_mut()
            .unwrap();
        operation.remove("resume_package_json");
        operation.remove("trials");
        legacy_serde_fingerprint(&campaign)
    };
    state.provenance.campaign_fingerprint = campaign_fingerprint(&state.base_plan);
    for scope in state
        .outer_scopes
        .iter_mut()
        .chain(std::iter::once(&mut state.refit_scope))
    {
        let plan =
            native_fold_hpo_study_plan(&state.base_plan, &scope.scope_id, &scope.inner_fold_set)
                .unwrap();
        scope.scope_plan_fingerprint = legacy_serde_fingerprint(&plan);
        scope.resume_state.provenance.campaign_fingerprint = campaign_fingerprint(&plan);
    }
    let validation = std::panic::catch_unwind(|| state.validate());
    let error = validation
        .expect("missing target must not panic")
        .unwrap_err()
        .to_string();
    assert!(error.contains("root target is absent"), "{error}");
    package.package_fingerprint = package.compute_fingerprint().unwrap();
    let json = serde_json::to_string(&package).unwrap();
    let read = std::panic::catch_unwind(|| native_fold_hpo_state_from_package_json(&json));
    let error = read
        .expect("public package reader must not panic")
        .unwrap_err()
        .to_string();
    assert!(error.contains("root target is absent"), "{error}");
}

#[test]
fn native_fold_hpo_complete_package_resume_matches_fresh_studies_and_refuses_scope_swap() {
    if !crate::test_runtime::available() {
        return;
    }
    let execute = |trials, package: Option<&PortablePredictorPackage>| {
        let mut fixture = native_fold_hpo_fixture(trials);
        if let Some(package) = package {
            methods_hpo_descriptor_mut(&mut fixture)["resume_package_json"] =
                serde_json::json!(serde_json::to_string(package).unwrap());
        }
        // Match the Python dict boundary before the first projection/FIT.
        // Historical graph fingerprints bind that initial representation;
        // sorting an arbitrary native fixture only after FIT changes it.
        let mut wire = serde_json::to_value(&fixture.request).unwrap();
        wire.sort_all_objects();
        fixture.request = serde_json::from_value(wire).unwrap();
        rebuild(&mut fixture);
        let mut store = InMemoryArtifactStore::new();
        run(
            &fixture,
            Arc::new(CallState::default()),
            &fold_hpo_witness_provider(&fixture),
            &mut store,
        )
        .unwrap()
    };
    let first = execute(2, None);
    let package = first
        .to_portable_predictor_package(
            "predictor:fold.resume",
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .unwrap();
    // Python persists contract dictionaries with sorted keys. This must keep
    // the native scope/campaign seals intact with serde_json/preserve_order.
    let mut wire = serde_json::to_value(&package).unwrap();
    wire.sort_all_objects();
    let package: PortablePredictorPackage = serde_json::from_value(wire).unwrap();
    native_fold_hpo_state_from_package_json(&serde_json::to_string(&package).unwrap()).unwrap();
    let resumed = execute(8, Some(&package));
    assert_eq!(
        resumed.execution_bundle.metadata["native_hpo_resumed_from_package_fingerprint"],
        serde_json::json!(package.package_fingerprint)
    );
    let fresh = execute(8, None);
    assert_eq!(resumed.selected_variant_id, fresh.selected_variant_id);
    assert_eq!(resumed.oof_averages, fresh.oof_averages);
    for (a, b) in resumed
        .native_fold_hpo_state
        .as_ref()
        .unwrap()
        .outer_scopes
        .iter()
        .chain(std::iter::once(
            &resumed.native_fold_hpo_state.as_ref().unwrap().refit_scope,
        ))
        .zip(
            fresh
                .native_fold_hpo_state
                .as_ref()
                .unwrap()
                .outer_scopes
                .iter()
                .chain(std::iter::once(
                    &fresh.native_fold_hpo_state.as_ref().unwrap().refit_scope,
                )),
        )
    {
        assert_eq!(a.resume_state.trial_history_len, 8);
        assert_eq!(a.winner_params, b.winner_params);
        assert_eq!(
            a.resume_state.completed_reports,
            b.resume_state.completed_reports
        );
        assert_eq!(a.resume_state.incumbent, b.resume_state.incumbent);
    }
    let mut swapped = package.clone();
    let state = swapped
        .execution_bundle
        .native_fold_hpo_state
        .as_mut()
        .unwrap();
    let previous = state.outer_scopes[0].resume_state.clone();
    state.outer_scopes[0].resume_state = state.outer_scopes[1].resume_state.clone();
    state.outer_scopes[1].resume_state = previous;
    swapped.package_fingerprint = swapped.compute_fingerprint().unwrap();
    let error = native_fold_hpo_state_from_package_json(&serde_json::to_string(&swapped).unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("scope") || error.contains("provenance"),
        "{error}"
    );
}

#[test]
fn native_pls_scale_ties_preserve_native_incumbent_and_resume_matches_full_budget() {
    if !crate::test_runtime::available() {
        return;
    }
    let execute = |trials, resume: Option<&PortablePredictorPackage>| {
        let mut fixture = fixture(true, false);
        use_native_pls_phase_profile(&mut fixture, Some(trials));
        if let Some(package) = resume {
            methods_hpo_descriptor_mut(&mut fixture)["resume_package_json"] =
                serde_json::json!(serde_json::to_string(package).unwrap());
            rebuild(&mut fixture);
        }
        let mut store = InMemoryArtifactStore::new();
        run(
            &fixture,
            Arc::new(CallState::default()),
            &provider(&fixture),
            &mut store,
        )
        .unwrap()
    };
    let first = execute(2, None);
    let package = first
        .to_portable_predictor_package(
            "predictor:scale.resume",
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .unwrap();
    let resumed = execute(6, Some(&package));
    let full = execute(6, None);
    for outcome in [&resumed, &full] {
        outcome.validate().unwrap();
        let state = outcome.native_hpo_resume_state.as_ref().unwrap();
        state.validate().unwrap();
        assert_eq!(state.trial_history_len, 6);
        assert_eq!(state.completed_reports.len(), 6);
        assert!(
            state
                .completed_reports
                .iter()
                .filter(|report| report.score.to_bits() == state.incumbent.score.to_bits())
                .count()
                > 1
        );
        let native_best = state
            .completed_reports
            .iter()
            .find(|report| report.trial_id == state.incumbent.trial_id)
            .unwrap();
        assert_eq!(native_best.variant_id, state.incumbent.variant_id);
        assert_eq!(native_best.score.to_bits(), state.incumbent.score.to_bits());
        let selected = state
            .completed_reports
            .iter()
            .find(|report| report.variant_id == outcome.selected_variant_id)
            .unwrap();
        assert_eq!(selected.score.to_bits(), native_best.score.to_bits());
        TrainingOutcome::from_json(&serde_json::to_string(outcome).unwrap()).unwrap();
    }
    assert_eq!(resumed.selected_variant_id, full.selected_variant_id);
    assert_eq!(resumed.oof_averages, full.oof_averages);
    let resumed_state = resumed.native_hpo_resume_state.as_ref().unwrap();
    let full_state = full.native_hpo_resume_state.as_ref().unwrap();
    assert_eq!(resumed_state.incumbent, full_state.incumbent);
    let normalize_durations = |entries: &[NativeHpoTerminalEvidence]| {
        let mut entries = entries.to_vec();
        for entry in &mut entries {
            assert!(entry.trial.duration.is_finite() && entry.trial.duration >= 0.0);
            entry.trial.duration = 0.0;
        }
        entries
    };
    assert_eq!(
        normalize_durations(&resumed_state.terminal_trials),
        normalize_durations(&full_state.terminal_trials)
    );
    assert_eq!(
        resumed_state.completed_reports,
        full_state.completed_reports
    );
}

fn provider(fixture: &Fixture) -> AttestedProvider {
    AttestedProvider {
        identity: Some(fixture.request.data_identities[0].clone()),
        relations: fixture.relations.clone(),
        contradictory_relations: None,
        omit_relations: false,
        next_handle: AtomicU64::new(0),
        methods_pls_enabled: fixture.request.controller_manifests.iter().any(|manifest| {
            manifest.controller_id.as_str() == METHODS_PLS_CONTROLLER_ID
                || manifest.controller_id.as_str() == "controller:methods.native.regression"
        }),
        methods_rows: BTreeMap::from([
            (SampleId::new("sample:1").unwrap(), [1.0, 1.0, 2.0, 2.0]),
            (SampleId::new("sample:2").unwrap(), [2.0, 4.0, -1.0, 1.0]),
            (SampleId::new("sample:3").unwrap(), [3.0, 9.0, 2.0, -2.0]),
            (SampleId::new("sample:4").unwrap(), [4.0, 16.0, -1.0, -7.0]),
            (
                SampleId::new("sample:5").unwrap(),
                [5.0, 25.0, -14.0, -14.0],
            ),
            (SampleId::new("sample:6").unwrap(), [6.0, 36.0, 23.0, -23.0]),
            (
                SampleId::new("sample:7").unwrap(),
                [7.0, 49.0, -14.0, -34.0],
            ),
            (SampleId::new("sample:8").unwrap(), [8.0, 64.0, 23.0, -47.0]),
        ]),
        methods_pls_feature_count: 2,
        methods_hpo_oof_target_offsets: BTreeMap::new(),
        fail_methods_hpo_trial_id: None,
        masked_targets: BTreeMap::new(),
    }
}

fn target_free_methods_provider(
    fixture: &Fixture,
    source: &TrainingOutcome,
    mut envelopes: BTreeMap<String, ExternalDataPlanEnvelope>,
) -> NumericPredictDataProvider {
    let source_provider = provider(fixture);
    let binding = source
        .effective_plan
        .node_plans
        .values()
        .find(|node| node.controller_id.as_str() == METHODS_PLS_CONTROLLER_ID)
        .and_then(|node| {
            node.data_bindings
                .iter()
                .find(|binding| binding.input_name == "x")
        })
        .expect("Methods PLS source plan has an x data binding")
        .clone();
    let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
    let sample_ids = source_provider
        .methods_rows
        .keys()
        .cloned()
        .collect::<Vec<_>>();
    let values = sample_ids
        .iter()
        .flat_map(|sample_id| {
            source_provider.methods_rows[sample_id][..source_provider.methods_pls_feature_count]
                .iter()
                .copied()
        })
        .collect::<Vec<_>>();
    let mut bindings = source
        .effective_plan
        .node_plans
        .values()
        .flat_map(|node| node.data_bindings.iter().cloned())
        .collect::<Vec<_>>();
    for binding in &mut bindings {
        let binding_key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
        binding.relation_fingerprint = envelopes
            .get(&binding_key)
            .expect("replay envelope exactly covers effective-plan bindings")
            .relation_fingerprint
            .clone();
    }
    let dataset = NumericView {
        y_validity_masks: None,
        x: NumericMatrix {
            rows: sample_ids.len(),
            cols: source_provider.methods_pls_feature_count,
            values,
        },
        sample_ids,
        y: None,
        target_names: vec!["protein".to_string()],
    };
    let data_content_fingerprint = numeric_predict_feature_content_fingerprint(&dataset.x)
        .expect("target-free Methods PLS rows have a canonical content fingerprint");
    envelopes
        .get_mut(&key)
        .expect("target-free replay envelope covers the Methods x binding")
        .data_content_fingerprint = Some(data_content_fingerprint.clone());
    NumericPredictDataProvider::new(
        ControllerId::new("controller:data.provider").unwrap(),
        bindings,
        envelopes,
        BTreeMap::from([(
            key,
            NumericPredictInput {
                data_content_profile: NUMERIC_PREDICT_CONTENT_PROFILE.to_string(),
                data_content_fingerprint,
                dataset,
            },
        )]),
    )
    .expect("target-free Methods provider must bind its exact PREDICT cohort")
}

// A different observation namespace changes genuine relation provenance while
// preserving every physical sample, numerical source row, target and group.
fn current_replay_relations(fixture: &Fixture) -> SampleRelationSet {
    let mut relations = fixture.relations.clone();
    for record in &mut relations.records {
        record.observation_id =
            ObservationId::new(format!("{}.replay", record.observation_id)).unwrap();
    }
    relations
}
fn current_replay_provider(fixture: &Fixture) -> AttestedProvider {
    let mut current = provider(fixture);
    current.relations = current_replay_relations(fixture);
    current
}
fn replay_envelopes_for_fixture(
    outcome: &TrainingOutcome,
    fixture: &Fixture,
) -> BTreeMap<String, ExternalDataPlanEnvelope> {
    replay_envelopes_with_relations(outcome, &current_replay_relations(fixture))
}

fn replay_envelopes_with_relations(
    outcome: &TrainingOutcome,
    relations: &SampleRelationSet,
) -> BTreeMap<String, ExternalDataPlanEnvelope> {
    let relation_fingerprint = relations.fingerprint().unwrap();
    outcome
        .execution_bundle
        .data_requirements
        .iter()
        .map(|requirement| {
            let key = requirement.key();
            (
                key.clone(),
                ExternalDataPlanEnvelope {
                    schema_version: EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION,
                    schema_fingerprint: requirement.schema_fingerprint.clone(),
                    plan_fingerprint: requirement.plan_fingerprint.clone(),
                    relation_fingerprint: Some(relation_fingerprint.clone()),
                    data_content_fingerprint: Some(content_hash(&format!("{key}:data"))),
                    target_content_fingerprint: Some(content_hash(&format!("{key}:target"))),
                    coordinator_relations: Some(relations.clone()),
                    predict_cohort: None,
                },
            )
        })
        .collect()
}

fn calibration_relations(sample_ids: &[SampleId]) -> SampleRelationSet {
    SampleRelationSet {
        records: sample_ids
            .iter()
            .enumerate()
            .map(|(index, sample_id)| {
                let mut relation = SampleRelation::new(
                    ObservationId::new(format!("observation:calibration:{}", index + 1)).unwrap(),
                    sample_id.clone(),
                );
                relation.origin_sample_id =
                    Some(sample(&format!("origin:calibration:{}", index + 1)));
                relation
            })
            .collect(),
    }
}

fn replay_request(outcome: &TrainingOutcome, phase: Phase) -> TrainingReplayRequest {
    let mut data_envelope_keys = outcome
        .execution_bundle
        .data_requirements
        .iter()
        .map(|requirement| requirement.key())
        .collect::<Vec<_>>();
    data_envelope_keys.sort();
    let mut output_binding_ids = outcome
        .outputs
        .iter()
        .map(|output| output.binding.binding_id.clone())
        .collect::<Vec<_>>();
    output_binding_ids.sort();
    let mut request = TrainingReplayRequest {
        schema_version: TRAINING_REPLAY_REQUEST_SCHEMA_VERSION,
        request_id: format!("replay:attached.{}", phase.as_str().to_ascii_lowercase()),
        source_outcome_fingerprint: outcome.outcome_fingerprint.clone(),
        phase,
        data_envelope_keys,
        output_binding_ids,
        request_fingerprint: "0".repeat(64),
    };
    request.request_fingerprint = request.compute_fingerprint().unwrap();
    request
}

fn content_hash(value: &str) -> String {
    let digest = Sha256::digest(value.as_bytes());
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn relations() -> SampleRelationSet {
    SampleRelationSet {
        records: (1..=4)
            .map(|index| {
                let mut relation = SampleRelation::new(
                    ObservationId::new(format!("observation:{index}")).unwrap(),
                    sample(&format!("sample:{index}")),
                );
                relation.group_id =
                    Some(GroupId::new(if index <= 2 { "group:0" } else { "group:1" }).unwrap());
                relation
            })
            .collect(),
    }
}

fn influence_manifest(
    request: &TrainingRequest,
    projection: &TrainingContractProjection,
    relations: &SampleRelationSet,
) -> TrainingInfluenceManifest {
    TrainingInfluenceManifest::derive_for_projection(projection, request, relations).unwrap()
}

fn resign_request(request: &mut TrainingRequest) {
    request.request_fingerprint = "0".repeat(64);
    request.request_fingerprint = request.compute_fingerprint().unwrap();
}

fn rebuild(fixture: &mut Fixture) {
    fixture
        .request
        .controller_manifests
        .sort_by(|left, right| left.controller_id.cmp(&right.controller_id));
    resign_request(&mut fixture.request);
    let projection = fixture.request.project().unwrap();
    fixture.preferred = projection.plan.variants[0].variant_id.clone();
    fixture.influence = influence_manifest(&fixture.request, &projection, &fixture.relations);
}

fn resign_outcome(outcome: &mut TrainingOutcome) {
    let plan_json = serde_json::to_string(&outcome.effective_plan).unwrap();
    outcome.effective_plan_fingerprint =
        parse_typed_json(&plan_json).unwrap().fingerprint().unwrap();
    outcome.outcome_fingerprint = "0".repeat(64);
    outcome.outcome_fingerprint = outcome.compute_fingerprint().unwrap();
}

fn legacy_serde_fingerprint(value: &impl serde::Serialize) -> String {
    let digest = Sha256::digest(serde_json::to_vec(value).unwrap());
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn sample(value: &str) -> SampleId {
    SampleId::new(value).unwrap()
}

fn first_json_difference(
    path: &str,
    left: &serde_json::Value,
    right: &serde_json::Value,
) -> Option<String> {
    match (left, right) {
        (serde_json::Value::Object(left), serde_json::Value::Object(right)) => left
            .keys()
            .chain(right.keys())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .find_map(|key| match (left.get(key), right.get(key)) {
                (Some(left), Some(right)) => {
                    first_json_difference(&format!("{path}.{key}"), left, right)
                }
                _ => Some(format!("{path}.{key}: missing on one side")),
            }),
        (serde_json::Value::Array(left), serde_json::Value::Array(right)) => {
            if left.len() != right.len() {
                return Some(format!(
                    "{path}: array length {} != {}",
                    left.len(),
                    right.len()
                ));
            }
            left.iter()
                .zip(right)
                .enumerate()
                .find_map(|(index, (left, right))| {
                    first_json_difference(&format!("{path}[{index}]"), left, right)
                })
        }
        _ if left == right => None,
        _ => Some(format!("{path}: {left} != {right}")),
    }
}

fn first_tcv_difference(
    path: &str,
    left: &dag_ml_core::canonical::TypedCanonicalValue,
    right: &dag_ml_core::canonical::TypedCanonicalValue,
) -> Option<String> {
    use dag_ml_core::canonical::TypedCanonicalValue;

    match (left, right) {
        (TypedCanonicalValue::Array(left), TypedCanonicalValue::Array(right)) => left
            .iter()
            .zip(right)
            .enumerate()
            .find_map(|(index, (left, right))| {
                first_tcv_difference(&format!("{path}[{index}]"), left, right)
            })
            .or_else(|| {
                (left.len() != right.len())
                    .then(|| format!("{path}: array length {} != {}", left.len(), right.len()))
            }),
        (TypedCanonicalValue::Object(left), TypedCanonicalValue::Object(right)) => {
            let keys = left
                .iter()
                .chain(right)
                .map(|(key, _)| key.as_str())
                .collect::<BTreeSet<_>>();
            keys.into_iter().find_map(|key| {
                let left = left
                    .iter()
                    .find(|(candidate, _)| candidate == key)
                    .map(|(_, value)| value);
                let right = right
                    .iter()
                    .find(|(candidate, _)| candidate == key)
                    .map(|(_, value)| value);
                match (left, right) {
                    (Some(left), Some(right)) => {
                        first_tcv_difference(&format!("{path}.{key}"), left, right)
                    }
                    _ => Some(format!("{path}.{key}: missing on one side")),
                }
            })
        }
        _ if left == right => None,
        _ => Some(format!("{path}: {left:?} != {right:?}")),
    }
}

fn node(value: &str) -> NodeId {
    NodeId::new(value).unwrap()
}

#[test]
fn native_methods_hpo_refuses_a_non_v1_search_space_before_execution() {
    if !crate::test_runtime::available() {
        return;
    }
    let mut fixture = fixture(true, false);
    add_portable_methods_hpo(&mut fixture);
    let descriptor = methods_hpo_descriptor_mut(&mut fixture);
    descriptor["study"]["search_space"]["parameters"][0]["high"] = serde_json::json!(2);
    rebuild(&mut fixture);
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();

    let error = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap_err();

    assert!(
        error
            .to_string()
            .contains("active `n_components` integer bounds 1..=3"),
        "unexpected error: {error}"
    );
    assert_eq!(state.total(), 0);
    assert!(store.is_empty());
}

#[test]
fn native_methods_hpo_refuses_legacy_free_resume_fields() {
    if !crate::test_runtime::available() {
        return;
    }
    let mut fixture = fixture(true, false);
    add_portable_methods_hpo(&mut fixture);
    let descriptor = methods_hpo_descriptor_mut(&mut fixture)
        .as_object_mut()
        .unwrap();
    descriptor.insert("resume_checkpoint".to_string(), serde_json::Value::Null);
    rebuild(&mut fixture);
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();

    let error = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap_err();

    assert!(
        error
            .to_string()
            .contains("unknown field `resume_checkpoint`"),
        "unexpected error: {error}"
    );
    assert_eq!(state.total(), 0);
    assert!(store.is_empty());
}

fn provider_with_declared_hpo_failure(fixture: &Fixture) -> AttestedProvider {
    let mut data = provider(fixture);
    // ABI 2.20 represents unresolved PLS components explicitly instead of
    // rejecting n_components=3 on this two-feature fixture. Retain the intended
    // failed-trial witness through an actual provider refusal, with unchanged
    // labels, native predictions and scoring. Do not manufacture score offsets.
    data.fail_methods_hpo_trial_id = Some(1);
    data
}

#[test]
fn native_methods_hpo_v1_equal_scores_refit_the_earliest_trial_once() {
    if !crate::test_runtime::available() {
        return;
    }
    let mut fixture = fixture(true, false);
    add_portable_methods_hpo(&mut fixture);
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap();
    outcome.validate().unwrap();
    let scores = outcome
        .score_set
        .reports
        .iter()
        .filter(|report| {
            report.producer_node.as_str() == "model:base"
                && report.partition == PredictionPartition::Validation
                && report
                    .fold_id
                    .as_ref()
                    .is_some_and(|fold| fold.as_str() == "avg")
        })
        .map(|report| report.metrics["rmse"].to_bits())
        .collect::<Vec<_>>();
    assert_eq!(scores.len(), 2, "one out-of-fold score for each trial");
    assert_eq!(scores[0], scores[1], "this fixture must give a tie");
    assert_eq!(outcome.selected_variant_id.as_str(), "hpo:trial:0");
    assert_eq!(state.count(Phase::Refit, "transform:snv"), 1);
}

#[test]
fn native_methods_hpo_runs_inside_training_and_refits_the_selected_pls_once() {
    if !crate::test_runtime::available() {
        return;
    }
    let mut fixture = fixture(true, false);
    add_portable_methods_hpo(&mut fixture);
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(
        &fixture,
        state.clone(),
        &provider_with_declared_hpo_failure(&fixture),
        &mut store,
    )
    .unwrap();

    outcome.validate().unwrap();
    assert!(outcome
        .selected_variant_id
        .as_str()
        .starts_with("hpo:trial:"));
    assert!(!outcome.oof_averages.is_empty());
    for average in &outcome.oof_averages {
        assert_eq!(
            outcome
                .score_set
                .reports
                .iter()
                .filter(|report| {
                    report.variant_id.as_ref() == Some(&outcome.selected_variant_id)
                        && report.producer_node == average.predictions.producer_node
                        && report.producer_port == average.predictions.producer_port
                        && report.partition == average.predictions.partition
                        && report.fold_id == average.predictions.fold_id
                        && report.level == average.predictions.level
                })
                .count(),
            1,
            "every retained HPO OOF block needs exactly one terminal score",
        );
    }
    let native_oof_rmse = outcome
        .score_set
        .reports
        .iter()
        .find(|report| {
            report.producer_node.as_str() == "model:base"
                && report.partition == PredictionPartition::Validation
                && report
                    .fold_id
                    .as_ref()
                    .is_some_and(|fold| fold.as_str() == "avg")
        })
        .unwrap()
        .metrics["rmse"];
    // Golden generated by libn4m 2.2 on the provider-owned four-row view.
    // PLS may use a platform BLAS, so retain numerical evidence without
    // requiring bitwise equality across supported native toolchains.
    assert!((native_oof_rmse - 3.328_227_381_906_01).abs() < 1.0e-10);
    assert!(outcome
        .execution_bundle
        .refit_artifacts
        .iter()
        .any(|record| record.artifact.kind == "n4m_model"));
    let resume_state = outcome
        .native_hpo_resume_state
        .as_ref()
        .expect("native HPO persists its complete resumable state in the outcome");
    resume_state.validate().unwrap();
    assert!(
        !resume_state.completed_proposals.is_empty(),
        "an initial native HPO outcome must never persist a report without its exact proposal"
    );
    assert_eq!(
        resume_state.completed_proposals.len(),
        resume_state.completed_reports.len(),
        "completed proposals and terminal OOF reports must remain one-to-one"
    );
    assert_eq!(
        resume_state.completed_proposals.len(),
        resume_state.candidates.len(),
        "completed proposals and candidate OOF evidence must remain one-to-one"
    );
    assert_eq!(
        resume_state.trial_history_len, 2,
        "initial total HPO budget is two"
    );
    assert_eq!(
        resume_state.completed_proposals.len(),
        1,
        "only one asked trial completed and supplied selectable OOF evidence"
    );
    assert_eq!(
        resume_state.trial_history_len as usize - resume_state.completed_proposals.len(),
        1,
        "the explicitly refused provider candidate stops after its first transform fold"
    );
    // Two transform folds for the completed candidate, one before the failed
    // candidate is rejected, then two selected FIT_CV folds. REFIT remains a
    // separate exactly-once full-data call.
    assert_eq!(state.count(Phase::FitCv, "transform:snv"), 5);
    assert_eq!(state.count(Phase::Refit, "transform:snv"), 1);
    // HPO provenance is a campaign artifact, never a control-only graph node
    // or special predictor-closure lineage record.
    assert_eq!(resume_state.operation_id, "hpo:methods");
    assert_eq!(resume_state.target_node_id, node("model:base"));
    assert_eq!(
        outcome.execution_bundle.native_hpo_resume_state.as_ref(),
        Some(resume_state)
    );
    assert!(outcome
        .execution_bundle
        .raw_artifact_payloads
        .values()
        .any(|payload| !payload.is_empty()));
    // A JSON round trip models a new process/controller receiving only the
    // durable outcome rather than any in-memory optimizer state.
    let replayed = TrainingOutcome::from_json(&serde_json::to_string(&outcome).unwrap()).unwrap();
    assert_eq!(
        replayed.native_hpo_resume_state,
        outcome.native_hpo_resume_state
    );
    assert_eq!(
        outcome.effective_plan.node_plans[&node("model:base")].params["n_components"],
        outcome.parameter_patches[0].value
    );
}

#[test]
fn native_methods_hpo_training_resume_keeps_selected_rerun_reports_identical() {
    if !crate::test_runtime::available() {
        return;
    }
    let mut first_fixture = fixture(true, false);
    add_portable_methods_hpo(&mut first_fixture);
    let mut first_store = InMemoryArtifactStore::new();
    let first = run(
        &first_fixture,
        Arc::new(CallState::default()),
        &provider_with_declared_hpo_failure(&first_fixture),
        &mut first_store,
    )
    .unwrap();
    let first = TrainingOutcome::from_json(&serde_json::to_string(&first).unwrap()).unwrap();
    let package = first
        .to_portable_predictor_package(
            "predictor:resume.segment",
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .unwrap();
    let first_resume_state = first
        .native_hpo_resume_state
        .as_ref()
        .expect("initial native HPO outcome must persist resume state");
    assert_eq!(
        first_resume_state.provenance.graph_fingerprint,
        package.effective_plan.graph_fingerprint
    );
    assert_eq!(
        first_resume_state.provenance.controller_fingerprint,
        package.effective_plan.controller_fingerprint
    );
    PortablePredictorPackage::from_json(&serde_json::to_string(&package).unwrap())
        .unwrap()
        .validate()
        .unwrap();
    let mut resumed_fixture = fixture(true, false);
    add_portable_methods_hpo(&mut resumed_fixture);
    let descriptor = methods_hpo_descriptor_mut(&mut resumed_fixture)
        .as_object_mut()
        .unwrap();
    descriptor.insert("trials".into(), serde_json::json!(3));
    descriptor.insert(
        "resume_package_json".into(),
        serde_json::to_value(serde_json::to_string(&package).unwrap()).unwrap(),
    );
    rebuild(&mut resumed_fixture);
    resumed_fixture.request =
        TrainingRequest::from_json(&serde_json::to_string(&resumed_fixture.request).unwrap())
            .unwrap();
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    let resumed = run(
        &resumed_fixture,
        state.clone(),
        &provider_with_declared_hpo_failure(&resumed_fixture),
        &mut store,
    )
    .expect("checkpoint resume must preserve selected rerun evidence");
    let resumed_resume_state = resumed
        .native_hpo_resume_state
        .as_ref()
        .expect("resumed native HPO outcome must persist resume state");
    assert_eq!(
        resumed_resume_state.provenance.graph_fingerprint,
        resumed.effective_plan.graph_fingerprint
    );
    assert_eq!(
        resumed_resume_state.provenance.controller_fingerprint,
        resumed.effective_plan.controller_fingerprint
    );
    assert_eq!(
        resumed_resume_state.provenance.graph_fingerprint,
        first_resume_state.provenance.graph_fingerprint,
        "resume-package bytes and requested total trial count must not alter immutable HPO plan provenance",
    );
    assert_eq!(resumed.selected_variant_id, first.selected_variant_id);
    assert_eq!(state.count(Phase::Refit, "transform:snv"), 1);
    let resumed_terminal_reports = resumed_resume_state
        .completed_reports
        .iter()
        .map(|completed| completed.report.clone())
        .collect::<Vec<_>>();
    assert_eq!(
        resumed.score_set.reports, resumed_terminal_reports,
        "the outcome ScoreSet must retain the merged terminal HPO report identities verbatim",
    );
    // The persisted selection evidence is deliberately the terminal
    // sample-level OOF average, not an invented per-fold score transcript.
    // `execute_training` must therefore match this exact report identity on
    // the selected rerun; this regression previously failed with the rerun's
    // full fold transcript compared against this one retained terminal report.
    let selected_terminal_reports = resumed
        .score_set
        .reports
        .iter()
        .filter(|report| report.variant_id.as_ref() == Some(&resumed.selected_variant_id))
        .collect::<Vec<_>>();
    assert_eq!(
        selected_terminal_reports.len(),
        1,
        "selected terminal HPO reports: {selected_terminal_reports:#?}"
    );
    let selected_terminal_report = selected_terminal_reports[0];
    assert_eq!(
        selected_terminal_report.producer_node.as_str(),
        "model:base"
    );
    assert_eq!(
        selected_terminal_report.producer_port.as_deref(),
        // `model:base` declares its sole prediction output as `oof` in the
        // fixture. The scheduler resolves the omitted request output port to
        // that declared graph port, and HPO terminal reports must preserve the
        // same canonical identity through resume and SELECT.
        Some("oof")
    );
    assert_eq!(
        selected_terminal_report.partition,
        PredictionPartition::Validation
    );
    assert!(selected_terminal_report
        .fold_id
        .as_ref()
        .is_some_and(|fold| fold.as_str() == "avg"));
    assert_eq!(selected_terminal_report.level, PredictionLevel::Sample);
    assert_eq!(resumed_resume_state.trial_history_len, 3);
    for prior in &first_resume_state.completed_reports {
        assert_eq!(
            resumed_resume_state
                .completed_reports
                .iter()
                .find(|completed| completed.trial_id == prior.trial_id)
                .unwrap(),
            prior
        );
    }
    for completed in &resumed_resume_state.completed_reports {
        assert_eq!(
            completed
                .report
                .metrics
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            [
                "mae",
                "mae:protein",
                "mse",
                "mse:protein",
                "r2",
                "r2:protein",
                "rmse",
                "rmse:protein"
            ]
        );
    }
    resumed.validate().unwrap();

    let mut uninterrupted_fixture = fixture(true, false);
    add_portable_methods_hpo(&mut uninterrupted_fixture);
    methods_hpo_descriptor_mut(&mut uninterrupted_fixture)
        .as_object_mut()
        .unwrap()
        .insert("trials".into(), serde_json::json!(3));
    rebuild(&mut uninterrupted_fixture);
    let mut uninterrupted_store = InMemoryArtifactStore::new();
    let uninterrupted = run(
        &uninterrupted_fixture,
        Arc::new(CallState::default()),
        &provider_with_declared_hpo_failure(&uninterrupted_fixture),
        &mut uninterrupted_store,
    )
    .unwrap();
    let uninterrupted_resume_state = uninterrupted.native_hpo_resume_state.as_ref().unwrap();
    assert_eq!(
        resumed_resume_state.trial_history_len,
        uninterrupted_resume_state.trial_history_len
    );
    assert_eq!(
        resumed_resume_state.completed_proposals,
        uninterrupted_resume_state.completed_proposals
    );
    assert_eq!(
        resumed_resume_state.completed_reports,
        uninterrupted_resume_state.completed_reports
    );
    assert_eq!(
        resumed_resume_state.incumbent,
        uninterrupted_resume_state.incumbent
    );
}

#[test]
fn native_methods_hpo_resume_merges_new_completed_evidence_before_validation() {
    if !crate::test_runtime::available() {
        return;
    }
    let mut initial_fixture = fixture(true, false);
    add_portable_methods_hpo(&mut initial_fixture);
    give_methods_hpo_seeded_three_fold_rows(&mut initial_fixture);
    let descriptor = methods_hpo_descriptor_mut(&mut initial_fixture);
    descriptor["study"]["optimizer"]["sampler"] = serde_json::json!("tpe");
    descriptor["study"]["optimizer"]["pruner"] = serde_json::json!("median");
    descriptor["study"]["optimizer"]["seed"] = serde_json::json!(51);
    descriptor["study"]["optimizer"]["n_startup_trials"] = serde_json::json!(2);
    descriptor["trials"] = serde_json::json!(2);
    rebuild(&mut initial_fixture);

    let mut initial_provider = provider(&initial_fixture);
    configure_deterministic_hpo_oof_provider(&mut initial_provider);
    initial_provider
        .methods_hpo_oof_target_offsets
        .insert(3, 0.125);
    let initial = run(
        &initial_fixture,
        Arc::new(CallState::default()),
        &initial_provider,
        &mut InMemoryArtifactStore::new(),
    )
    .expect("initial two-trial TPE/Median campaign");
    let initial_resume = initial
        .native_hpo_resume_state
        .as_ref()
        .expect("initial campaign persists resume evidence")
        .clone();
    assert_eq!(initial_resume.trial_history_len, 2);
    assert_eq!(initial_resume.completed_proposals.len(), 2);
    assert_ne!(
        initial_resume.completed_reports[0].score.to_bits(),
        initial_resume.completed_reports[1].score.to_bits(),
        "the resume witness must not depend on SELECT's anti-tie rejection"
    );
    let package = initial
        .to_portable_predictor_package(
            "predictor:tpe-median.completed-resume",
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .expect("initial campaign produces a portable resume package");
    let package_json = serde_json::to_string(&package).unwrap();

    let mut resumed_fixture = fixture(true, false);
    add_portable_methods_hpo(&mut resumed_fixture);
    give_methods_hpo_seeded_three_fold_rows(&mut resumed_fixture);
    let descriptor = methods_hpo_descriptor_mut(&mut resumed_fixture);
    descriptor["study"]["optimizer"]["sampler"] = serde_json::json!("tpe");
    descriptor["study"]["optimizer"]["pruner"] = serde_json::json!("median");
    descriptor["study"]["optimizer"]["seed"] = serde_json::json!(51);
    descriptor["study"]["optimizer"]["n_startup_trials"] = serde_json::json!(2);
    descriptor["trials"] = serde_json::json!(4);
    descriptor["resume_package_json"] = serde_json::json!(package_json);
    rebuild(&mut resumed_fixture);

    let mut resumed_provider = provider(&resumed_fixture);
    configure_deterministic_hpo_oof_provider(&mut resumed_provider);
    resumed_provider
        .methods_hpo_oof_target_offsets
        .insert(3, 0.125);
    let resumed = run(
        &resumed_fixture,
        Arc::new(CallState::default()),
        &resumed_provider,
        &mut InMemoryArtifactStore::new(),
    )
    .expect("resumed campaign merges old and fresh completed evidence");
    let resumed_resume = resumed
        .native_hpo_resume_state
        .as_ref()
        .expect("resumed campaign persists merged evidence");
    resumed_resume.validate().unwrap();
    assert_eq!(resumed_resume.trial_history_len, 4);
    assert_eq!(
        &resumed_resume.terminal_trials[..initial_resume.terminal_trials.len()],
        initial_resume.terminal_trials.as_slice(),
        "resume must preserve the old terminal native ledger verbatim"
    );

    let new_completed = resumed_resume
        .terminal_trials
        .iter()
        .filter(|entry| entry.trial.id >= 2 && entry.trial.status == HpoTrialStatus::Completed)
        .map(|entry| entry.trial.id)
        .collect::<BTreeSet<_>>();
    assert!(
        !new_completed.is_empty(),
        "the witness must exercise fresh COMPLETED evidence after resume"
    );
    let completed_ids = resumed_resume
        .completed_proposals
        .iter()
        .map(|proposal| proposal.trial_id)
        .collect::<BTreeSet<_>>();
    assert!(new_completed.is_subset(&completed_ids));
    assert_eq!(
        resumed_resume
            .completed_proposals
            .iter()
            .filter(|proposal| proposal.trial_id < 2)
            .cloned()
            .collect::<Vec<_>>(),
        initial_resume.completed_proposals
    );
    assert_eq!(
        resumed_resume
            .completed_reports
            .iter()
            .filter(|report| report.trial_id < 2)
            .cloned()
            .collect::<Vec<_>>(),
        initial_resume.completed_reports
    );
    assert_eq!(
        resumed_resume
            .candidates
            .iter()
            .filter(|candidate| candidate.trial_id < 2)
            .cloned()
            .collect::<Vec<_>>(),
        initial_resume.candidates
    );
}

#[test]
fn native_methods_hpo_tpe_median_operation_preserves_terminal_ledger_through_package_resume() {
    if !crate::test_runtime::available() {
        return;
    }
    // This runs the production-shaped operation end-to-end: an attested
    // provider feeds the Methods PLS controller, proposals are evaluated by
    // the sequential scheduler, and the registered Methods tuner owns the
    // native TPE/Median study.  It must not regress to a test-only evaluator
    // or a synthetic optimizer transcript.
    // First establish, through the same real controller/provider/fold path but
    // with no pruner, that trial 2's `n_components=3` OOF score is worse than
    // the completed component-2 baseline. The following TPE/Median operation
    // uses the identical space, seed and data, so its PRUNED state is native
    // evidence rather than a test-injected optimizer outcome.
    let mut baseline_fixture = fixture(true, false);
    add_portable_methods_hpo(&mut baseline_fixture);
    give_methods_hpo_four_train_rows(&mut baseline_fixture);
    let descriptor = methods_hpo_descriptor_mut(&mut baseline_fixture);
    descriptor["study"]["optimizer"]["sampler"] = serde_json::json!("tpe");
    descriptor["study"]["optimizer"]["pruner"] = serde_json::json!("none");
    descriptor["study"]["optimizer"]["seed"] = serde_json::json!(51);
    descriptor["study"]["optimizer"]["n_startup_trials"] = serde_json::json!(2);
    descriptor["trials"] = serde_json::json!(3);
    rebuild(&mut baseline_fixture);
    let mut baseline_provider = provider(&baseline_fixture);
    configure_deterministic_hpo_oof_provider(&mut baseline_provider);
    let baseline = run(
        &baseline_fixture,
        Arc::new(CallState::default()),
        &baseline_provider,
        &mut InMemoryArtifactStore::new(),
    )
    .expect("unpruned TPE baseline evaluates the third PLS component");
    let baseline_trials = &baseline
        .native_hpo_resume_state
        .as_ref()
        .expect("baseline preserves native terminal evidence")
        .terminal_trials;
    assert_eq!(
        baseline_trials
            .iter()
            .map(|entry| (entry.trial.id, entry.trial.status))
            .collect::<Vec<_>>(),
        vec![
            (0, HpoTrialStatus::Completed),
            (1, HpoTrialStatus::Completed),
            (2, HpoTrialStatus::Completed),
        ],
        "no-pruner baseline must evaluate native TPE trial 2"
    );
    let trial_score = |trial_id| {
        baseline_trials
            .iter()
            .find(|entry| entry.trial.id == trial_id)
            .and_then(|entry| entry.trial.score)
            .expect("completed baseline trial has a native score")
    };
    assert!(
        trial_score(2) > trial_score(0),
        "component 3 must be demonstrably worse OOF than component 2 before Median pruning"
    );

    let mut initial_fixture = fixture(true, false);
    add_portable_methods_hpo(&mut initial_fixture);
    give_methods_hpo_four_train_rows(&mut initial_fixture);
    let descriptor = methods_hpo_descriptor_mut(&mut initial_fixture);
    descriptor["study"]["optimizer"]["sampler"] = serde_json::json!("tpe");
    descriptor["study"]["optimizer"]["pruner"] = serde_json::json!("median");
    descriptor["study"]["optimizer"]["seed"] = serde_json::json!(51);
    descriptor["study"]["optimizer"]["n_startup_trials"] = serde_json::json!(2);
    descriptor["trials"] = serde_json::json!(3);
    rebuild(&mut initial_fixture);

    let mut initial_provider = provider(&initial_fixture);
    configure_deterministic_hpo_oof_provider(&mut initial_provider);
    let mut initial_store = InMemoryArtifactStore::new();
    let initial = run(
        &initial_fixture,
        Arc::new(CallState::default()),
        &initial_provider,
        &mut initial_store,
    )
    .expect("initial TPE/Median native HPO operation");
    assert_eq!(
        initial.compute_fingerprint().unwrap(),
        initial.outcome_fingerprint,
        "operation returned a self-inconsistent outcome",
    );
    let initial_json = serde_json::to_string(&initial).unwrap();
    let round_tripped: TrainingOutcome = serde_json::from_str(&initial_json).unwrap();
    let initial_value: serde_json::Value = serde_json::from_str(&initial_json).unwrap();
    let round_tripped_value = serde_json::to_value(&round_tripped).unwrap();
    let reserialized_json = serde_json::to_string(&round_tripped).unwrap();
    assert_eq!(
        round_tripped.compute_fingerprint().unwrap(),
        initial.outcome_fingerprint,
        "native TPE/Median outcome fingerprint must survive its JSON boundary; first JSON difference: {:?}",
        (
            first_json_difference("$", &initial_value, &round_tripped_value),
            first_tcv_difference(
                "$",
                &parse_typed_json(&initial_json).unwrap(),
                &parse_typed_json(&reserialized_json).unwrap(),
            ),
        ),
    );
    let initial = TrainingOutcome::from_json(&initial_json)
        .expect("initial terminal evidence survives its outcome JSON boundary");
    let package = initial
        .to_portable_predictor_package(
            "predictor:tpe-median.resume",
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .expect("portable package carries the complete native resume state");
    let package_json = serde_json::to_string(&package).unwrap();
    PortablePredictorPackage::from_json(&package_json)
        .expect("package JSON is the only accepted resume boundary")
        .validate()
        .unwrap();

    let mut resumed_fixture = fixture(true, false);
    add_portable_methods_hpo(&mut resumed_fixture);
    give_methods_hpo_four_train_rows(&mut resumed_fixture);
    let descriptor = methods_hpo_descriptor_mut(&mut resumed_fixture);
    descriptor["study"]["optimizer"]["sampler"] = serde_json::json!("tpe");
    descriptor["study"]["optimizer"]["pruner"] = serde_json::json!("median");
    descriptor["study"]["optimizer"]["seed"] = serde_json::json!(51);
    descriptor["study"]["optimizer"]["n_startup_trials"] = serde_json::json!(2);
    descriptor["trials"] = serde_json::json!(4);
    descriptor["resume_package_json"] = serde_json::json!(package_json);
    rebuild(&mut resumed_fixture);
    resumed_fixture.request =
        TrainingRequest::from_json(&serde_json::to_string(&resumed_fixture.request).unwrap())
            .unwrap();

    let resumed_state = Arc::new(CallState::default());
    let mut resumed_provider = provider(&resumed_fixture);
    configure_deterministic_hpo_oof_provider(&mut resumed_provider);
    // Trial 3 is requested only after the native TPE/Median sequence has
    // completed trials 0/1 and terminalized trial 2 as PRUNED. This is a real
    // data-provider refusal keyed by `NumericViewRequest.variant_id`, not a
    // fabricated optimizer terminal transition.
    resumed_provider.fail_methods_hpo_trial_id = Some(3);
    let mut resumed_store = InMemoryArtifactStore::new();
    let resumed = run(
        &resumed_fixture,
        resumed_state.clone(),
        &resumed_provider,
        &mut resumed_store,
    )
    .expect("TPE/Median package resume must execute through the scheduler");
    resumed.validate().unwrap();
    let resumed_ledger = &resumed
        .native_hpo_resume_state
        .as_ref()
        .expect("resumed operation persists its terminal native ledger")
        .terminal_trials;
    assert_eq!(
        resumed_ledger
            .iter()
            .map(|entry| (entry.trial.id, entry.trial.status))
            .collect::<Vec<_>>(),
        vec![
            (0, HpoTrialStatus::Completed),
            (1, HpoTrialStatus::Completed),
            (2, HpoTrialStatus::Pruned),
            (3, HpoTrialStatus::Failed),
        ],
        "native TPE/Median terminal order/reasons: {resumed_ledger:#?}"
    );
    assert!(resumed_ledger.iter().any(|entry| {
        entry
            .trial
            .intermediates
            .iter()
            .any(|intermediate| intermediate.step == 0)
    }));

    // The normal DAG-ML SELECT decision, not a tuner-side marker, must agree
    // exactly with the native incumbent; the campaign performs one SELECT and
    // the selected variant is refit once after (never inside) optimization.
    assert_eq!(resumed.execution_bundle.selections.len(), 1);
    let decision = resumed.execution_bundle.selections.values().next().unwrap();
    let incumbent = &resumed.native_hpo_resume_state.as_ref().unwrap().incumbent;
    assert_eq!(
        decision.selected_candidate_id,
        incumbent.variant_id.as_str()
    );
    assert_eq!(decision.selected_score.to_bits(), incumbent.score.to_bits());
    assert_eq!(resumed.selected_variant_id, incumbent.variant_id);
    assert_eq!(resumed_state.count(Phase::Refit, "transform:snv"), 1);

    let mut uninterrupted_fixture = fixture(true, false);
    add_portable_methods_hpo(&mut uninterrupted_fixture);
    give_methods_hpo_four_train_rows(&mut uninterrupted_fixture);
    let descriptor = methods_hpo_descriptor_mut(&mut uninterrupted_fixture);
    descriptor["study"]["optimizer"]["sampler"] = serde_json::json!("tpe");
    descriptor["study"]["optimizer"]["pruner"] = serde_json::json!("median");
    descriptor["study"]["optimizer"]["seed"] = serde_json::json!(51);
    descriptor["study"]["optimizer"]["n_startup_trials"] = serde_json::json!(2);
    descriptor["trials"] = serde_json::json!(4);
    rebuild(&mut uninterrupted_fixture);
    let uninterrupted_state = Arc::new(CallState::default());
    let mut uninterrupted_provider = provider(&uninterrupted_fixture);
    configure_deterministic_hpo_oof_provider(&mut uninterrupted_provider);
    uninterrupted_provider.fail_methods_hpo_trial_id = Some(3);
    let mut uninterrupted_store = InMemoryArtifactStore::new();
    let uninterrupted = run(
        &uninterrupted_fixture,
        uninterrupted_state.clone(),
        &uninterrupted_provider,
        &mut uninterrupted_store,
    )
    .expect("uninterrupted TPE/Median native HPO operation");
    let uninterrupted_resume = uninterrupted.native_hpo_resume_state.as_ref().unwrap();
    let resumed_resume = resumed.native_hpo_resume_state.as_ref().unwrap();
    // Native wall-clock duration is observability rather than semantic optimizer
    // identity: two independently executed, otherwise identical TPE runs have
    // distinct elapsed times. Every durable trial is still required to carry a
    // finite non-negative duration; compare all remaining terminal evidence
    // exactly, including IDs, ordering, parameters, statuses, scores,
    // intermediates, structured failures, and variant identity.
    let semantic_ledger = |ledger: &Vec<dag_ml_core::NativeHpoTerminalEvidence>| {
        let mut semantic = ledger.clone();
        for entry in &mut semantic {
            assert!(
                entry.trial.duration.is_finite() && entry.trial.duration >= 0.0,
                "native trial {} has an invalid duration",
                entry.trial.id
            );
            entry.trial.duration = 0.0;
        }
        semantic
    };
    assert_eq!(
        semantic_ledger(&resumed_resume.terminal_trials),
        semantic_ledger(&uninterrupted_resume.terminal_trials)
    );
    assert_eq!(resumed_resume.incumbent, uninterrupted_resume.incumbent);
    assert_eq!(
        resumed.selected_variant_id,
        uninterrupted.selected_variant_id
    );
    assert_eq!(uninterrupted.execution_bundle.selections.len(), 1);
    assert_eq!(uninterrupted_state.count(Phase::Refit, "transform:snv"), 1);
}

#[test]
fn native_methods_hpo_replay_hydrates_n4mm_from_json_bundle_in_fresh_controller() {
    if !crate::test_runtime::available() {
        return;
    }
    let mut fixture = fixture(true, false);
    add_portable_methods_hpo(&mut fixture);
    use_studio_pls_regression_v1_params(&mut fixture);
    // Keep the live REFIT output as an independent numerical oracle for every
    // host-resolved PREDICT row. Without this expansion REFIT covers samples
    // 1..=4 while this provider's inference cohort correctly covers 1..=8.
    give_methods_hpo_four_train_rows(&mut fixture);
    rebuild(&mut fixture);
    let mut source_store = InMemoryArtifactStore::new();
    let source = run(
        &fixture,
        Arc::new(CallState::default()),
        &provider(&fixture),
        &mut source_store,
    )
    .expect("source native Methods HPO training");
    let source_params = &source.effective_plan.node_plans[&node("model:base")].params;
    assert_eq!(source_params["copy"], serde_json::json!(true));
    assert_eq!(source_params["max_iter"], serde_json::json!(500));
    assert_eq!(source_params["scale"], serde_json::json!(true));
    assert_eq!(source_params["tol"], serde_json::json!(1.0e-6));
    assert!(source.replayable_phases.contains(&Phase::Predict));
    assert!(!source.execution_bundle.raw_artifact_payloads.is_empty());
    let mut missing_payload = source.execution_bundle.clone();
    missing_payload.raw_artifact_payloads.clear();
    assert!(missing_payload
        .validate()
        .unwrap_err()
        .to_string()
        .contains("must exactly cover RAW refit artifacts"));
    let mut orphan_payload = source.execution_bundle.clone();
    orphan_payload.raw_artifact_payloads.insert(
        ArtifactId::new("artifact:orphan.n4mm").unwrap(),
        vec![0].into(),
    );
    assert!(orphan_payload
        .validate()
        .unwrap_err()
        .to_string()
        .contains("must exactly cover RAW refit artifacts"));

    // A JSON boundary models a different process.  The replay registry is new
    // and the fallback store deliberately has no old fitted-model handles;
    // only `ExecutionBundle::raw_artifact_payloads` may make PREDICT work.
    let source = TrainingOutcome::from_json(&serde_json::to_string(&source).unwrap()).unwrap();
    let request = replay_request(&source, Phase::Predict);
    let fresh_state = Arc::new(CallState::default());
    let methods_controller = Arc::new(MethodsPlsController::new(methods_runtime()));
    let mut fresh_controllers = controllers(&fixture, fresh_state.clone(), false);
    fresh_controllers
        .register(Box::new(SharedMethodsPlsController(
            methods_controller.clone(),
        )))
        .unwrap();
    let empty_fallback_store = InMemoryArtifactStore::new();

    // Artifact hydration precedes graph execution. A provider refusal after
    // hydration must roll the invocation-local payload back instead of
    // growing controller state on every failed replay.
    let mut refusing_provider = current_replay_provider(&fixture);
    refusing_provider.methods_pls_enabled = false;
    let error = execute_attached_training_replay(AttachedTrainingReplayInput {
        source: &source,
        request: &request,
        outcome_id: "replay:methods-hpo.n4mm.provider-refusal".to_string(),
        run_id: RunId::new("run:methods-hpo.replay.provider-refusal").unwrap(),
        controllers: &fresh_controllers,
        data_provider: &refusing_provider,
        artifact_store: &empty_fallback_store,
        data_envelopes: &replay_envelopes_for_fixture(&source, &fixture),
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect_err("provider refusal must abort after N4MM hydration");
    assert!(error
        .to_string()
        .contains("test provider intentionally has no portable Methods PLS view"));
    assert_eq!(methods_controller.hydrated_payload_count().unwrap(), 0);
    let failed_replay_transform_calls = fresh_state.count(Phase::Predict, "transform:snv");

    let replay = execute_attached_training_replay(AttachedTrainingReplayInput {
        source: &source,
        request: &request,
        outcome_id: "replay:methods-hpo.n4mm".to_string(),
        run_id: RunId::new("run:methods-hpo.replay").unwrap(),
        controllers: &fresh_controllers,
        data_provider: &current_replay_provider(&fixture),
        artifact_store: &empty_fallback_store,
        data_envelopes: &replay_envelopes_for_fixture(&source, &fixture),
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect("fresh controller should hydrate durable N4MM payload");

    // PREDICT is host-resolved (`sample_ids == None`), so matching REFIT and
    // replay cohorts is a fixture choice rather than a scheduler assumption.
    // It lets the live native model attest every imported N4MM output row.
    let expected = &source.outputs[0].predictions[0];
    let actual = &replay.outputs[0].predictions[0];
    assert_eq!(
        expected.sample_ids,
        (1..=8)
            .map(|index| sample(&format!("sample:{index}")))
            .collect::<Vec<_>>()
    );
    assert_eq!(expected.sample_ids, actual.sample_ids);
    assert_eq!(expected.values.len(), actual.values.len());
    for ((sample_id, expected), actual) in expected
        .sample_ids
        .iter()
        .zip(&expected.values)
        .zip(&actual.values)
    {
        assert_eq!(expected.len(), actual.len());
        for (expected, actual) in expected.iter().zip(actual.iter()) {
            assert!(
                (expected - actual).abs() < 1.0e-12,
                "hydrated N4MM prediction for {sample_id} drifted: expected {expected}, got {actual}"
            );
        }
    }

    // A fresh inference cohort is intentionally target-free. The exact same
    // native N4MM controller must accept it without replacing the absent
    // target identity with a training-time sentinel.
    let mut target_free_envelopes = replay_envelopes_for_fixture(&source, &fixture);
    for envelope in target_free_envelopes.values_mut() {
        envelope.target_content_fingerprint = None;
    }
    let target_free_provider =
        target_free_methods_provider(&fixture, &source, target_free_envelopes.clone());
    let target_free = execute_attached_training_replay(AttachedTrainingReplayInput {
        source: &source,
        request: &request,
        outcome_id: "replay:methods-hpo.n4mm.target-free".to_string(),
        run_id: RunId::new("run:methods-hpo.replay.target-free").unwrap(),
        controllers: &fresh_controllers,
        data_provider: &target_free_provider,
        artifact_store: &empty_fallback_store,
        data_envelopes: &target_free_envelopes,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect("fresh native Methods PREDICT must accept an X-only cohort");
    assert!(target_free
        .input_data_identities
        .iter()
        .all(|identity| identity.target_content_fingerprint.is_none()));
    assert_eq!(target_free.outputs[0].predictions[0], *actual);
    assert_eq!(methods_controller.hydrated_payload_count().unwrap(), 0);

    // Hydrated handles are invocation-local and consumed once. Reusing the
    // same otherwise-fresh registry must hydrate a distinct capability from
    // the durable bundle rather than depend on state left by the first replay.
    let replay_again = execute_attached_training_replay(AttachedTrainingReplayInput {
        source: &source,
        request: &request,
        outcome_id: "replay:methods-hpo.n4mm.again".to_string(),
        run_id: RunId::new("run:methods-hpo.replay.again").unwrap(),
        controllers: &fresh_controllers,
        data_provider: &current_replay_provider(&fixture),
        artifact_store: &empty_fallback_store,
        data_envelopes: &replay_envelopes_for_fixture(&source, &fixture),
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect("same controller should rehydrate N4MM for each replay invocation");
    assert_eq!(replay_again.outputs[0].predictions[0], *actual);

    // The deployable package follows the same raw-payload route. Native
    // portable loading must never ask a host-sidecar resolver for a handle.
    let package = source
        .to_portable_predictor_package(
            "predictor:methods-hpo.n4mm",
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .unwrap();
    let package =
        PortablePredictorPackage::from_json(&serde_json::to_string(&package).unwrap()).unwrap();

    // Existing retained-cache outcomes stay byte-for-byte on their historical
    // path.  This native HPO campaign has no graph OOF edge, so its retained
    // payload set is empty but still present because the request asked to
    // retain caches.
    let retained_caches = source
        .portable_prediction_caches
        .as_ref()
        .expect("the retained-cache source preserves its payload-set member");
    let retained_facets = native_training_facets(&source, &package)
        .expect("retained-cache outcomes remain valid native packages");
    assert_eq!(
        retained_facets
            .members
            .get("dagml/prediction.json")
            .unwrap(),
        stable_json_bytes(retained_caches).unwrap().as_slice(),
        "a retained cache payload set keeps its canonical owner bytes"
    );

    // Model the strict terminal facade's legal absence of retained OOF cache
    // payloads without modifying the source Package or Outcome in place.  The
    // absent prediction facet is allowed only because the bundle has no OOF
    // requirements/cache records and the effective graph has no requires_oof
    // edge. Re-signing models a real portable JSON boundary.
    assert!(source.execution_bundle.prediction_requirements.is_empty());
    assert!(source.execution_bundle.prediction_caches.is_empty());
    assert!(source
        .effective_plan
        .graph_plan
        .graph
        .edges
        .iter()
        .all(|edge| !edge.contract.requires_oof));
    let mut strict_source = source.clone();
    strict_source.portable_prediction_caches = None;
    resign_outcome(&mut strict_source);
    strict_source.validate().unwrap();
    let strict_package = strict_source
        .to_portable_predictor_package(
            "predictor:methods-hpo.strict-terminal",
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .unwrap();
    let strict_package =
        PortablePredictorPackage::from_json(&serde_json::to_string(&strict_package).unwrap())
            .unwrap();
    let facets = native_training_facets(&strict_source, &strict_package)
        .expect("a strict terminal native package proves absence of retained OOF caches");
    assert_eq!(
        facets.members["dagml/model.json"],
        without_states(|| stable_json_bytes(&strict_package)).unwrap()
    );
    assert_eq!(
        facets.members["dagml/result.json"],
        without_states(|| stable_json_bytes(&strict_source)).unwrap()
    );
    assert!(!facets.members.contains_key("dagml/prediction.json"));
    assert!(!facets
        .graph
        .artifacts
        .iter()
        .any(|facet| facet.kind == ArtifactFacetKind::Prediction));
    assert!(facets.members.keys().all(|path| !path.contains("receipt")));
    let closure = native_fixture_closure(&facets, "model");
    assert_eq!(
        closure.root().identity().fingerprint,
        strict_package.package_fingerprint
    );
    assert_eq!(
        closure.evidence().unwrap().identity().fingerprint,
        strict_source.outcome_fingerprint
    );
    assert!(closure
        .evidence()
        .unwrap()
        .training_outcome()
        .unwrap()
        .portable_prediction_caches
        .is_none());
    assert!(!closure.runtime_requirements().is_empty());
    for requirement in closure.runtime_requirements() {
        assert_eq!(requirement.artifact_kind, "n4m_model");
        assert_eq!(requirement.abi_major, 2);
    }
    // This fresh scientific witness remains tied to this run's exact package
    // and predictions. The frozen Core oracle transport has its own test below.
    let native_package = closure.root().predictor_package().unwrap().clone();
    let native_loaded = native_package
        .load_with(|record| {
            panic!(
                "facet-loaded native artifact `{}` unexpectedly requested a host-sidecar handle",
                record.artifact.id
            )
        })
        .unwrap();
    let native_replay_state = Arc::new(CallState::default());
    let native_methods = Arc::new(MethodsPlsController::new(methods_runtime()));
    let mut native_controllers = controllers(&fixture, native_replay_state, false);
    native_controllers
        .register(Box::new(SharedMethodsPlsController(native_methods.clone())))
        .unwrap();
    let native_request = replay_request(&strict_source, Phase::Predict);
    let native_replay = execute_loaded_predictor_replay(LoadedPredictorReplayInput {
        predictor: &native_loaded,
        request: &native_request,
        outcome_id: "replay:core-archive.methods-hpo.n4mm".to_string(),
        run_id: RunId::new("run:core-archive.methods-hpo.replay").unwrap(),
        controllers: &native_controllers,
        data_provider: &current_replay_provider(&fixture),
        data_envelopes: &replay_envelopes_for_fixture(&strict_source, &fixture),
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect("fresh controller must replay the facet-loaded native package");
    assert_eq!(native_replay.outputs[0].predictions[0], *actual);
    assert_eq!(native_methods.hydrated_payload_count().unwrap(), 0);

    let mut host_sidecar = package.clone();
    host_sidecar.fitted_artifact_mode = FittedArtifactMode::AllowHostSidecar;
    for binding in &mut host_sidecar.artifact_bindings {
        binding.load_mode = ArtifactLoadMode::HostSidecar;
    }
    host_sidecar.package_fingerprint = host_sidecar.compute_fingerprint().unwrap();
    assert!(native_training_facets(&source, &host_sidecar)
        .unwrap_err()
        .to_string()
        .contains("host-sidecar"));
    let mut missing_raw_payload = package.clone();
    missing_raw_payload
        .execution_bundle
        .raw_artifact_payloads
        .clear();
    missing_raw_payload.package_fingerprint = missing_raw_payload.compute_fingerprint().unwrap();
    assert!(native_training_facets(&source, &missing_raw_payload).is_err());
    let loaded = package
        .clone()
        .load_with(|record| {
            panic!(
                "native-portable artifact `{}` unexpectedly requested a host-sidecar handle",
                record.artifact.id
            )
        })
        .unwrap();
    let unknown_controllers = RuntimeControllerRegistry::new();
    assert!(execute_loaded_predictor_replay(LoadedPredictorReplayInput {
        predictor: &loaded,
        request: &request,
        outcome_id: "replay:loaded.methods-hpo.unknown-controller".to_string(),
        run_id: RunId::new("run:loaded.methods-hpo.unknown-controller").unwrap(),
        controllers: &unknown_controllers,
        data_provider: &current_replay_provider(&fixture),
        data_envelopes: &replay_envelopes_for_fixture(&source, &fixture),
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .unwrap_err()
    .to_string()
    .contains("is not registered"));
    let loaded_replay = execute_loaded_predictor_replay(LoadedPredictorReplayInput {
        predictor: &loaded,
        request: &request,
        outcome_id: "replay:loaded.methods-hpo.n4mm".to_string(),
        run_id: RunId::new("run:loaded.methods-hpo.replay").unwrap(),
        controllers: &fresh_controllers,
        data_provider: &current_replay_provider(&fixture),
        data_envelopes: &replay_envelopes_for_fixture(&source, &fixture),
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect("loaded package should hydrate durable N4MM payload");
    assert_eq!(loaded_replay.outputs[0].predictions[0], *actual);
    assert_eq!(
        fresh_state.count(Phase::Predict, "transform:snv"),
        // target-bound, target-free, repeated attached, then loaded-package
        // replay all use the same fresh registry; the native facet route owns
        // a separate registry below.
        failed_replay_transform_calls + 4
    );
    assert_eq!(methods_controller.hydrated_payload_count().unwrap(), 0);
}

#[test]
fn native_methods_pipeline_round_trips_native_facets_into_fresh_predict() {
    if !crate::test_runtime::available() {
        return;
    }
    let mut fixture = fixture(true, false);
    give_methods_hpo_four_train_rows(&mut fixture);
    use_portable_methods_pipeline(&mut fixture);
    let mut native_provider = provider(&fixture);
    native_provider.methods_pls_feature_count = 4;
    let mut source_store = InMemoryArtifactStore::new();
    let source = run(
        &fixture,
        Arc::new(CallState::default()),
        &native_provider,
        &mut source_store,
    )
    .expect("native Methods pipeline FIT_CV and REFIT");

    assert_eq!(source.effective_plan.node_plans.len(), 1);
    assert!(source.effective_plan.graph_plan.graph.edges.is_empty());
    let artifact = &source.execution_bundle.refit_artifacts[0].artifact;
    let descriptor = artifact
        .native_predictor_descriptor
        .as_ref()
        .expect("new pipeline publication carries its inspected descriptor");
    assert_eq!(descriptor.format_version, 3);
    assert_eq!(
        artifact.abi_min_minor,
        Some(nirs4all::methods::METHODS_COMPONENT_RESOLUTION_N4MM_MIN_ABI_MINOR)
    );
    let pipeline = descriptor.pipeline.as_ref().unwrap();
    assert_eq!(pipeline.savgol_window, 3);
    assert_eq!(pipeline.savgol_poly_degree, 2);
    assert_eq!(pipeline.raw_n_features, 4);
    assert_eq!(pipeline.model_n_features, 4);

    let package = source
        .to_portable_predictor_package(
            "predictor:methods.pipeline-v2",
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .expect("pipeline N4MM is a portable predictor");
    let facets = native_training_facets(&source, &package)
        .expect("pipeline Package V2 closes its native scientific facets");
    let closure = native_fixture_closure(&facets, "model");
    let requirement = closure.runtime_requirements().first().unwrap();
    assert_eq!(requirement.artifact_kind, "n4m_model");
    assert_eq!(
        requirement.abi_min_minor,
        nirs4all::methods::METHODS_COMPONENT_RESOLUTION_N4MM_MIN_ABI_MINOR
    );
    // Exact root bytes cross the semantic boundary; no process-local model
    // handle or preprocessed matrix is used to reconstruct the package.
    assert_eq!(
        *closure.root().complete_json().unwrap(),
        stable_json_bytes(&package).unwrap()
    );
    let native_package = closure.root().predictor_package().unwrap().clone();
    let loaded = native_package
        .load_with(|record| {
            panic!(
                "native pipeline artifact `{}` unexpectedly requested a host handle",
                record.artifact.id
            )
        })
        .unwrap();
    let request = replay_request(&source, Phase::Predict);
    let methods_controller = Arc::new(MethodsPlsController::new(methods_runtime()));
    let mut fresh_controllers = controllers(&fixture, Arc::new(CallState::default()), false);
    fresh_controllers
        .register(Box::new(SharedMethodsPlsController(
            methods_controller.clone(),
        )))
        .unwrap();
    native_provider.relations = current_replay_relations(&fixture);
    let replay = execute_loaded_predictor_replay(LoadedPredictorReplayInput {
        predictor: &loaded,
        request: &request,
        outcome_id: "replay:methods.pipeline-v2".to_string(),
        run_id: RunId::new("run:methods.pipeline-v2.replay").unwrap(),
        controllers: &fresh_controllers,
        data_provider: &native_provider,
        data_envelopes: &replay_envelopes_for_fixture(&source, &fixture),
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect("fresh controller imports N4MM v2 and predicts raw X");
    let mut expected_predictions = source.outputs[0].predictions.clone();
    for (expected, actual) in expected_predictions
        .iter_mut()
        .zip(&replay.outputs[0].predictions)
    {
        expected.prediction_id.clone_from(&actual.prediction_id);
    }
    assert_eq!(replay.outputs[0].predictions, expected_predictions);
    assert_eq!(methods_controller.hydrated_payload_count().unwrap(), 0);
}

#[test]
fn native_methods_full_refit_executes_on_a_fresh_attested_cohort() {
    if !crate::test_runtime::available() {
        return;
    }
    let mut fixture = fixture(true, false);
    add_portable_methods_hpo(&mut fixture);
    fixture
        .request
        .controller_manifests
        .iter_mut()
        .find(|manifest| manifest.controller_id.as_str() == "controller:transform.mock")
        .expect("fixture transform manifest")
        .capabilities
        .insert(ControllerCapability::SupportsPortableFullRefit);
    give_methods_hpo_four_train_rows(&mut fixture);
    rebuild(&mut fixture);
    let mut source_store = InMemoryArtifactStore::new();
    let source = run(
        &fixture,
        Arc::new(CallState::default()),
        &provider(&fixture),
        &mut source_store,
    )
    .expect("source native Methods training");
    let package = source
        .to_portable_predictor_package(
            "predictor:methods.full-refit.source",
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .expect("portable Methods source package");
    let recipe = PortableRefitRecipe::derive_from_package(&package, "recipe:methods.full")
        .expect("Methods controller explicitly supports portable full refit");

    let mut target_identities = fixture.request.data_identities.clone();
    for identity in &mut target_identities {
        identity.data_content_fingerprint = "c".repeat(64);
        identity.target_content_fingerprint = "d".repeat(64);
        identity.identity_fingerprint = "0".repeat(64);
        identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
    }
    let mut target_request = fixture.request.clone();
    target_request.data_identities = target_identities.clone();
    target_request.request_fingerprint = "0".repeat(64);
    target_request.request_fingerprint = target_request.compute_fingerprint().unwrap();
    let mut target_provider = provider(&fixture);
    target_provider.identity = Some(target_identities[0].clone());
    let mut binding_changed_request = target_request.clone();
    let replacement_schema = "e".repeat(64);
    for bindings in binding_changed_request.campaign.data_bindings.values_mut() {
        for binding in bindings {
            binding.schema_fingerprint = replacement_schema.clone();
        }
    }
    for identity in &mut binding_changed_request.data_identities {
        identity.schema_fingerprint = replacement_schema.clone();
        identity.identity_fingerprint = "0".repeat(64);
        identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
    }
    binding_changed_request.request_fingerprint = "0".repeat(64);
    binding_changed_request.request_fingerprint =
        binding_changed_request.compute_fingerprint().unwrap();
    let changed_binding_plan =
        derive_portable_full_refit_target_plan(&recipe, &package, &binding_changed_request)
            .expect("a new cohort binding derives a selected-parent REFIT plan");
    assert_ne!(
        changed_binding_plan.campaign_fingerprint, source.effective_plan.campaign_fingerprint,
        "new cohort envelope identity must be retained in the V3 child plan"
    );
    assert_eq!(
        changed_binding_plan
            .campaign
            .data_bindings
            .values()
            .next()
            .unwrap()[0]
            .schema_fingerprint,
        replacement_schema,
        "only the target request contributes the target binding identity"
    );
    let target_plan = derive_portable_full_refit_target_plan(&recipe, &package, &target_request)
        .expect("target cohort plan derives from the selected parent recipe");
    assert_eq!(
        target_plan
            .variants
            .iter()
            .find(|variant| variant.variant_id == recipe.selected_variant_id)
            .expect("selected parent variant remains present")
            .fingerprint,
        recipe.selected_variant_fingerprint,
        "the target cohort may replace bindings/folds but cannot select another variant"
    );
    let execution = execute_portable_full_refit(PortableFullRefitExecutionInput {
        recipe: &recipe,
        source_package: &package,
        target_plan: &target_plan,
        target_training_request: &target_request,
        target_training_request_fingerprint: target_request.request_fingerprint.clone(),
        target_data_identities: &target_identities,
        target_training_influence: &fixture.influence,
        run_id: RunId::new("run:methods.full-refit.target").unwrap(),
        controllers: &controllers(&fixture, Arc::new(CallState::default()), true),
        data_provider: &target_provider,
    })
    .expect("fresh target cohort executes exactly one portable full refit");
    assert!(!execution.results.is_empty());
    assert!(!execution.refit_artifacts.is_empty());
    assert_eq!(
        execution.raw_artifact_payloads.len(),
        execution.refit_artifacts.len(),
        "every refit artifact must be detached from the execution-local controller"
    );
    assert!(execution.refit_artifacts.iter().all(|record| {
        execution
            .raw_artifact_payloads
            .get(&record.artifact.id)
            .is_some_and(|payload| !payload.is_empty())
    }));
    let refit_package = build_portable_refit_package_v3(PortableRefitPackageV3BuildInput {
        package_id: "predictor:methods.full-refit.child".to_string(),
        outcome_id: "outcome:methods.full-refit.child".to_string(),
        bundle_id: BundleId::new("bundle:methods.full-refit.child").unwrap(),
        recipe: &recipe,
        source_package: &package,
        target_plan: &target_plan,
        target_training_request: &target_request,
        target_data_identities: &target_identities,
        target_training_influence: &fixture.influence,
        execution: &execution,
    })
    .expect("fresh full refit writes a detached V3 child package");
    refit_package.validate().unwrap();
    assert!(
        refit_package
            .outcome
            .execution_bundle
            .refit_artifacts
            .iter()
            .all(|record| record.prediction_requirement_keys.is_empty()),
        "V3 owns trained REFIT artifacts, never the parent CV OOF cache dependencies"
    );
    let refit_json = serde_json::to_string(&refit_package).unwrap();
    assert_eq!(
        PortableRefitPackageV3::from_json(&refit_json).unwrap(),
        refit_package,
        "V3 child package round-trips through strict TCV1 JSON"
    );
    assert_eq!(
        refit_package.outcome.execution_bundle.raw_artifact_payloads,
        execution.raw_artifact_payloads,
        "V3 package owns the exact detached REFIT bytes, not controller handles"
    );
    let facets = build_native_refit_facets(refit_json.as_bytes())
        .expect("DAG-ML assembles the exact native Package3 refit closure");
    let closure = native_fixture_closure(&facets, "full_refit");
    assert_eq!(closure.root().content_type().version, 3);
    assert_eq!(
        closure.root().identity().fingerprint,
        refit_package.package_fingerprint
    );
    assert!(
        closure.evidence().is_none(),
        "a standalone child invents no parent score"
    );
    assert_eq!(closure.root().refit_package().unwrap(), &refit_package);
    let complete = closure.root().complete_json().unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&complete).unwrap(),
        serde_json::from_str::<serde_json::Value>(&refit_json).unwrap()
    );
    for state in closure.state_members() {
        assert_eq!(
            facets.members.get(&state.member_path),
            execution.raw_artifact_payloads.get(&state.artifact_id),
            "native state member byte-equals the detached V3 payload"
        );
    }
    let runtime_bundle = refit_package
        .outcome
        .to_runtime_replay_bundle()
        .expect("validated V3 child derives a scheduler-only replay bundle");
    runtime_bundle
        .validate_against_plan(&refit_package.outcome.effective_plan)
        .unwrap();
    assert_eq!(
        runtime_bundle.raw_artifact_payloads, execution.raw_artifact_payloads,
        "runtime projection preserves the exact V3 raw artifact inventory"
    );
    let mut v3_replay_request = replay_request(&source, Phase::Predict);
    v3_replay_request.request_id = "replay:methods.full-refit.v3".to_string();
    v3_replay_request.source_outcome_fingerprint =
        refit_package.outcome.outcome_fingerprint.clone();
    v3_replay_request.request_fingerprint = "0".repeat(64);
    v3_replay_request.request_fingerprint = v3_replay_request.compute_fingerprint().unwrap();
    let replay_envelopes = replay_envelopes_for_fixture(&source, &fixture);
    let methods_binding = refit_package
        .outcome
        .effective_plan
        .node_plans
        .values()
        .find(|node| node.controller_id.as_str() == METHODS_PLS_CONTROLLER_ID)
        .and_then(|node| {
            node.data_bindings
                .iter()
                .find(|binding| binding.input_name == "x")
        })
        .expect("V3 Methods replay has an x data binding");
    let methods_key =
        data_binding_requirement_key(&methods_binding.node_id, &methods_binding.input_name);
    let replay_provider = current_replay_provider(&fixture);
    let replay_sample_ids = replay_provider
        .methods_rows
        .keys()
        .cloned()
        .collect::<Vec<_>>();
    let replay_values = replay_sample_ids
        .iter()
        .flat_map(|sample_id| {
            replay_provider.methods_rows[sample_id][..replay_provider.methods_pls_feature_count]
                .iter()
                .copied()
        })
        .collect::<Vec<_>>();
    let replay_inputs = BTreeMap::from([(
        methods_key,
        NumericView {
            y_validity_masks: None,
            sample_ids: replay_sample_ids.clone(),
            x: NumericMatrix {
                values: replay_values,
                rows: replay_sample_ids.len(),
                cols: replay_provider.methods_pls_feature_count,
            },
            y: None,
            target_names: vec!["protein".to_string()],
        },
    )]);
    let v3_replay =
        execute_loaded_methods_portable_refit_replay_v3(MethodsPortableRefitReplayInputV3 {
            package: &refit_package,
            request: &v3_replay_request,
            data_envelopes: &replay_envelopes,
            methods_inputs: &replay_inputs,
            runtime: methods_runtime(),
            supplemental_controllers: controllers(&fixture, Arc::new(CallState::default()), false),
            outcome_id: "replay:methods.full-refit.v3".to_string(),
            run_id: RunId::new("run:methods.full-refit.v3").unwrap(),
            warnings: Vec::new(),
            diagnostics: BTreeMap::new(),
        })
        .expect("a fresh Methods registry rehydrates and predicts from V3 raw artifacts");
    assert!(!v3_replay.outputs.is_empty());
    v3_replay
        .validate_against(&refit_package, &v3_replay_request)
        .unwrap();
    let v3_replay_json = serde_json::to_string(&v3_replay).unwrap();
    assert_eq!(
        PortableRefitReplayOutcomeV3::from_json_for_package(
            &v3_replay_json,
            &refit_package,
            &v3_replay_request,
        )
        .unwrap(),
        v3_replay,
        "V3 replay evidence strict-round-trips only with its exact child package and request"
    );
    let mut missing_payload = execution.clone();
    missing_payload
        .raw_artifact_payloads
        .remove(&missing_payload.refit_artifacts[0].artifact.id);
    assert!(
        build_portable_refit_package_v3(PortableRefitPackageV3BuildInput {
            package_id: "predictor:methods.full-refit.missing".to_string(),
            outcome_id: "outcome:methods.full-refit.missing".to_string(),
            bundle_id: BundleId::new("bundle:methods.full-refit.missing").unwrap(),
            recipe: &recipe,
            source_package: &package,
            target_plan: &target_plan,
            target_training_request: &target_request,
            target_data_identities: &target_identities,
            target_training_influence: &fixture.influence,
            execution: &missing_payload,
        })
        .is_err()
    );
    assert_ne!(
        execution.provenance.target_data_identities_fingerprint,
        recipe.parent_outcome.data_identities_fingerprint
    );
}

#[test]
fn native_training_refuses_hpo_without_the_provider_pls_capability_before_data_work() {
    if !crate::test_runtime::available() {
        return;
    }
    let mut fixture = fixture(true, false);
    add_portable_methods_hpo(&mut fixture);
    let state = Arc::new(CallState::default());
    let mut provider = provider(&fixture);
    provider.methods_pls_enabled = false;
    let mut store = InMemoryArtifactStore::new();
    let error = run(&fixture, state.clone(), &provider, &mut store).unwrap_err();

    assert!(error
        .to_string()
        .contains("test provider intentionally has no portable Methods PLS view"));
    assert_eq!(provider.next_handle.load(Ordering::SeqCst), 0);
    assert_eq!(state.total(), 0);
    assert!(store.is_empty());
}
mod xl03_native_refit_families {
    use super::*;

    fn fixture_for_family(role_pipeline: bool) -> Fixture {
        let mut fixture = fixture(true, false);
        if role_pipeline {
            use_native_pls_phase_profile(&mut fixture, None);
        } else {
            use_portable_methods_pipeline(&mut fixture);
            let registry = derive_host_controller_registry(
                &methods_estimator_host_controller_specs(&methods_runtime()).unwrap(),
            )
            .unwrap();
            let manifest = registry
                .manifests()
                .find(|manifest| manifest.controller_id.as_str() == "controller:n4m.regressor")
                .expect("live manifest exposes the genuine N4ME regressor")
                .clone();
            // No fixture capability injection: V3 admission must be declared
            // by production controller derivation from the native manifest.
            assert!(manifest
                .capabilities
                .contains(&ControllerCapability::SupportsPortableFullRefit));
            let model = fixture.request.graph.nodes.first_mut().unwrap();
            model.operator = Some(serde_json::json!("n4m:models.pls.pls_regression"));
            model.params = BTreeMap::from([
                (
                    "method_id".into(),
                    serde_json::json!("models.pls.pls_regression"),
                ),
                ("n_components".into(), serde_json::json!(1)),
                ("solver".into(), serde_json::json!("nipals")),
                ("center_x".into(), serde_json::json!(true)),
                ("center_y".into(), serde_json::json!(true)),
                ("scale_x".into(), serde_json::json!(true)),
                ("scale_y".into(), serde_json::json!(true)),
            ]);
            model.ports.outputs.clone_from(&manifest.output_ports);
            fixture.request.options.outputs[0].port_name = Some("y_hat".into());
            fixture.request.controller_manifests = vec![manifest];
        }
        give_methods_hpo_four_train_rows(&mut fixture);
        rebuild(&mut fixture);
        for manifest in &fixture.request.controller_manifests {
            assert!(manifest
                .capabilities
                .contains(&ControllerCapability::SupportsPortableFullRefit));
        }
        fixture
    }

    fn native_controllers() -> RuntimeControllerRegistry {
        let mut registry = RuntimeControllerRegistry::new();
        register_methods(&mut registry, methods_runtime()).unwrap();
        registry
    }

    fn cycle(role_pipeline: bool) {
        let family = if role_pipeline {
            "role-pls"
        } else {
            "n4me-pls"
        };
        let fixture = fixture_for_family(role_pipeline);
        let request_before = serde_json::to_vec(&fixture.request).unwrap();
        let mut parent_provider = provider(&fixture);
        parent_provider.methods_pls_enabled = true;
        let parent = {
            let registry = native_controllers();
            execute_training(TrainingExecutionInput {
                request: &fixture.request,
                outcome_id: format!("outcome:xl03.{family}.parent"),
                run_id: RunId::new(format!("run:xl03.{family}.parent")).unwrap(),
                bundle_id: BundleId::new(format!("bundle:xl03.{family}.parent")).unwrap(),
                controllers: &registry,
                data_provider: &parent_provider,
                relations: &fixture.relations,
                training_influence: &fixture.influence,
                artifact_store: &mut InMemoryArtifactStore::new(),
                warnings: Vec::new(),
                diagnostics: BTreeMap::new(),
            })
            .expect("parent executes genuine native CV/SELECT/REFIT")
        }; // Every original controller and its handles are now gone.
        assert!(!parent.oof_averages.is_empty());
        let source_package = parent
            .to_portable_predictor_package(
                format!("package:xl03.{family}.parent"),
                FittedArtifactMode::PortableRequired,
                ArtifactLoadMode::NativePortable,
            )
            .unwrap();
        let source_before = serde_json::to_vec(&source_package).unwrap();
        let recipe = PortableRefitRecipe::derive_from_package(
            &source_package,
            format!("recipe:xl03.{family}"),
        )
        .expect("production capability admits the real native full-refit recipe");
        let mut target_provider = provider(&fixture);
        target_provider.methods_pls_enabled = true;
        for row in target_provider.methods_rows.values_mut() {
            row[0] += 0.25;
            row[1] *= 0.75;
            row[3] = 2.0 * row[3] + 0.3 * row[0] + 1.0;
        }
        let mut target_request = fixture.request.clone();
        for identity in &mut target_request.data_identities {
            identity.data_content_fingerprint = content_hash(
                &serde_json::to_string(
                    &target_provider
                        .methods_rows
                        .iter()
                        .map(|(id, row)| (id, &row[..2]))
                        .collect::<Vec<_>>(),
                )
                .unwrap(),
            );
            identity.target_content_fingerprint = content_hash(
                &serde_json::to_string(
                    &target_provider
                        .methods_rows
                        .iter()
                        .map(|(id, row)| (id, row[3]))
                        .collect::<Vec<_>>(),
                )
                .unwrap(),
            );
            identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
        }
        resign_request(&mut target_request);
        target_provider.identity = Some(target_request.data_identities[0].clone());
        let target_before = serde_json::to_vec(&target_request).unwrap();
        let plan =
            derive_portable_full_refit_target_plan(&recipe, &source_package, &target_request)
                .unwrap();
        let execution = {
            let registry = native_controllers();
            execute_portable_full_refit(PortableFullRefitExecutionInput {
                recipe: &recipe,
                source_package: &source_package,
                target_plan: &plan,
                target_training_request: &target_request,
                target_training_request_fingerprint: target_request.request_fingerprint.clone(),
                target_data_identities: &target_request.data_identities,
                target_training_influence: &fixture.influence,
                run_id: RunId::new(format!("run:xl03.{family}.target")).unwrap(),
                controllers: &registry,
                data_provider: &target_provider,
            })
            .unwrap()
        };
        assert_eq!(execution.results.len(), 1);
        assert!(execution
            .results
            .iter()
            .all(|result| result.lineage.phase == Phase::Refit));
        assert_eq!(execution.refit_artifacts.len(), 1);
        let record = &execution.refit_artifacts[0];
        let raw = &execution.raw_artifact_payloads[&record.artifact.id];
        assert_ne!(
            raw,
            &source_package.execution_bundle.raw_artifact_payloads[&source_package
                .execution_bundle
                .refit_artifacts[0]
                .artifact
                .id],
            "fresh target REFIT must not copy the parent's learned bytes"
        );
        if role_pipeline {
            assert_eq!(record.artifact.kind, "methods_role_pipeline");
            assert_eq!(
                record.artifact.controller_id.as_str(),
                METHODS_NATIVE_REGRESSION_CONTROLLER
            );
            assert_eq!(
                record.artifact.plugin.as_deref(),
                Some("dagml.methods.native.regression")
            );
            assert_eq!(record.artifact.plugin_version.as_deref(), Some("1.0.0"));
            let inspected = inspect_methods_role_pipeline_params(raw, &methods_runtime()).unwrap();
            assert_eq!(
                inspected["steps"][0]["methodId"],
                "models.pls.pls_regression"
            );
            assert_eq!(
                inspected["model_params"],
                serde_json::json!({"n_components":1,"scale":true})
            );
        } else {
            assert!(raw.starts_with(b"N4ME"));
            assert_eq!(record.artifact.abi_major, Some(2));
            assert_eq!(record.artifact.abi_min_minor, Some(13));
            assert!(record.artifact.plugin.is_none());
            assert_eq!(
                record.artifact.controller_id.as_str(),
                "controller:n4m.regressor"
            );
        }
        let child = build_portable_refit_package_v3(PortableRefitPackageV3BuildInput {
            package_id: format!("package:xl03.{family}.child"),
            outcome_id: format!("outcome:xl03.{family}.child"),
            bundle_id: BundleId::new(format!("bundle:xl03.{family}.child")).unwrap(),
            recipe: &recipe,
            source_package: &source_package,
            target_plan: &plan,
            target_training_request: &target_request,
            target_data_identities: &target_request.data_identities,
            target_training_influence: &fixture.influence,
            execution: &execution,
        })
        .unwrap();
        let child_bytes = serde_json::to_vec(&child).unwrap();
        let facets = build_native_refit_facets(&child_bytes).unwrap();
        let closure = native_fixture_closure(&facets, "full_refit");
        let state = closure
            .state_members()
            .iter()
            .find(|state| state.artifact_id == record.artifact.id)
            .unwrap();
        assert_eq!(&facets.members[&state.member_path], raw);
        assert_eq!(state.sha256, content_hash_bytes(raw));
        let requirement = closure
            .runtime_requirements()
            .iter()
            .find(|requirement| requirement.artifact_id == record.artifact.id)
            .unwrap();
        assert_eq!(requirement.artifact_kind, record.artifact.kind);
        assert_eq!(requirement.abi_major, 2);
        assert_eq!(
            requirement.abi_min_minor,
            if role_pipeline { 14 } else { 13 }
        );
        let complete = closure.root().complete_json().unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&complete).unwrap(),
            serde_json::from_slice::<serde_json::Value>(&child_bytes).unwrap()
        );
        let loaded = closure.root().refit_package().unwrap().clone();
        assert_eq!(loaded, child);
        assert_eq!(
            loaded.outcome.execution_bundle.raw_artifact_payloads,
            execution.raw_artifact_payloads
        );
        let mut replay_request = replay_request(&parent, Phase::Predict);
        replay_request.source_outcome_fingerprint = loaded.outcome.outcome_fingerprint.clone();
        replay_request.request_fingerprint = replay_request.compute_fingerprint().unwrap();
        let replay_before = serde_json::to_vec(&replay_request).unwrap();
        let samples = vec![
            SampleId::new("predict.new.2").unwrap(),
            SampleId::new("predict.new.1").unwrap(),
        ];
        let current_relations = calibration_relations(&samples);
        let mut envelopes = replay_envelopes_with_relations(&parent, &current_relations);
        let key = data_binding_requirement_key(&node("model:base"), "x");
        let x = NumericMatrix {
            rows: 2,
            cols: 2,
            values: vec![3.25, 8.0, 6.25, 28.0],
        };
        envelopes.get_mut(&key).unwrap().data_content_fingerprint =
            Some(numeric_predict_feature_content_fingerprint(&x).unwrap());
        envelopes.get_mut(&key).unwrap().target_content_fingerprint = None;
        let inputs = BTreeMap::from([(
            key,
            NumericView {
                y_validity_masks: None,
                sample_ids: samples.clone(),
                x,
                y: None,
                target_names: vec!["protein".into()],
            },
        )]);
        let replay =
            execute_loaded_methods_portable_refit_replay_v3(MethodsPortableRefitReplayInputV3 {
                package: &loaded,
                request: &replay_request,
                data_envelopes: &envelopes,
                methods_inputs: &inputs,
                runtime: methods_runtime(),
                supplemental_controllers: RuntimeControllerRegistry::new(),
                outcome_id: format!("replay:xl03.{family}"),
                run_id: RunId::new(format!("run:xl03.{family}.predict")).unwrap(),
                warnings: Vec::new(),
                diagnostics: BTreeMap::new(),
            })
            .unwrap();
        replay.validate_against(&loaded, &replay_request).unwrap();
        assert!(replay
            .lineage
            .iter()
            .all(|entry| entry.phase == Phase::Predict));
        assert_eq!(replay.outputs.len(), 1);
        assert_eq!(replay.outputs[0].predictions[0].sample_ids, samples);
        assert_eq!(
            serde_json::to_vec(&fixture.request).unwrap(),
            request_before
        );
        assert_eq!(serde_json::to_vec(&target_request).unwrap(), target_before);
        assert_eq!(serde_json::to_vec(&source_package).unwrap(), source_before);
        assert_eq!(serde_json::to_vec(&replay_request).unwrap(), replay_before);
        let mut forged = loaded.clone();
        let states = &mut forged.outcome.execution_bundle.raw_artifact_payloads;
        let state = states.get_mut(&record.artifact.id).unwrap();
        let mut bytes = state.to_vec();
        bytes[0] ^= 1;
        *state = bytes.into();
        assert!(forged.validate().is_err());
        assert!(build_native_refit_facets(&serde_json::to_vec(&forged).unwrap()).is_err());
        let mut foreign_request = replay_request.clone();
        foreign_request.source_outcome_fingerprint = parent.outcome_fingerprint.clone();
        foreign_request.request_fingerprint = foreign_request.compute_fingerprint().unwrap();
        assert!(execute_loaded_methods_portable_refit_replay_v3(
            MethodsPortableRefitReplayInputV3 {
                package: &loaded,
                request: &foreign_request,
                data_envelopes: &envelopes,
                methods_inputs: &inputs,
                runtime: methods_runtime(),
                supplemental_controllers: RuntimeControllerRegistry::new(),
                outcome_id: "replay:xl03.foreign".into(),
                run_id: RunId::new("run:xl03.foreign").unwrap(),
                warnings: Vec::new(),
                diagnostics: BTreeMap::new(),
            }
        )
        .is_err());
        if let Some(directory) = std::env::var_os("DAGML_XL03_CAPTURE_DIR") {
            let directory = PathBuf::from(directory);
            std::fs::create_dir_all(&directory).unwrap();
            let write = |suffix: &str, value: serde_json::Value| {
                std::fs::write(
                    directory.join(format!("{family}-{suffix}.json")),
                    serde_json::to_vec_pretty(&value).unwrap(),
                )
                .unwrap();
            };
            write(
                "parent-package-v2",
                serde_json::to_value(&source_package).unwrap(),
            );
            write("package-v3", serde_json::to_value(&loaded).unwrap());
            write(
                "target-request",
                serde_json::to_value(&target_request).unwrap(),
            );
            write(
                "replay-request",
                serde_json::to_value(&replay_request).unwrap(),
            );
            write(
                "replay-envelopes",
                serde_json::to_value(&envelopes).unwrap(),
            );
            let inputs_json = inputs.iter().map(|(key, dataset)| {
                dataset.validate("captured PREDICT input", false).unwrap();
                assert!(dataset.y.is_none(), "PREDICT capture must remain target-free");
                (key.clone(), serde_json::json!({
                    "sample_ids": dataset.sample_ids,
                    "x": dataset.x.values.chunks_exact(dataset.x.cols).map(|row| row.to_vec()).collect::<Vec<_>>(),
                    "y": null,
                    "target_names": dataset.target_names,
                }))
            }).collect::<BTreeMap<_, _>>();
            write("replay-inputs", serde_json::to_value(&inputs_json).unwrap());
            write("replay-outcome", serde_json::to_value(&replay).unwrap());
            if role_pipeline {
                // V2's real trained parent is an independent cross-host replay
                // fixture, not an alias of the freshly refitted V3 state.
                let parent_request = super::replay_request(&parent, Phase::Predict);
                let parent_replay =
                    execute_loaded_methods_predictor_replay(MethodsPortablePredictorReplayInput {
                        package: &source_package,
                        request: &parent_request,
                        data_envelopes: &envelopes,
                        methods_inputs: &inputs,
                        runtime: methods_runtime(),
                        outcome_id: "replay:xl03.role-pls.parent".into(),
                        run_id: RunId::new("run:xl03.role-pls.parent.predict").unwrap(),
                        warnings: Vec::new(),
                        diagnostics: BTreeMap::new(),
                    })
                    .unwrap();
                assert!(parent_replay
                    .lineage
                    .iter()
                    .all(|entry| entry.phase == Phase::Predict));
                write(
                    "v2-replay-request",
                    serde_json::to_value(parent_request).unwrap(),
                );
                write(
                    "v2-replay-outcome",
                    serde_json::to_value(parent_replay).unwrap(),
                );
            }
            write(
                "oracle-data",
                serde_json::json!({"family":family,
                "X":target_provider.methods_rows.values().map(|row|row[..2].to_vec()).collect::<Vec<_>>(),
                "y":target_provider.methods_rows.values().map(|row|row[3]).collect::<Vec<_>>(),
                "parent_X":parent_provider.methods_rows.values().map(|row|row[..2].to_vec()).collect::<Vec<_>>(),
                "parent_y":parent_provider.methods_rows.values().map(|row|row[3]).collect::<Vec<_>>(),
                "parent_sample_ids":parent_provider.methods_rows.keys().collect::<Vec<_>>(),
                "sample_ids":target_provider.methods_rows.keys().collect::<Vec<_>>(),
                "predict_X":[[3.25,8.0],[6.25,28.0]],"predict_ids":samples,
                "n_components":1,"scale":true}),
            );
        }
    }

    fn content_hash_bytes(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    #[test]
    fn xl03_native_n4me_true_parent_refit_v3_and_cold_replay() {
        if !crate::test_runtime::available() {
            return;
        }
        cycle(false);
    }

    #[test]
    fn xl03_native_role_pls_true_parent_refit_v3_and_cold_replay() {
        if !crate::test_runtime::available() {
            return;
        }
        cycle(true);
    }
}

#[test]
fn native_methods_hpo_chained_resume_binds_immediate_parent_without_nested_packages() {
    if !crate::test_runtime::available() {
        return;
    }
    let key = "native_hpo_resumed_from_package_fingerprint";
    let mut parent: Option<PortablePredictorPackage> = None;
    let mut baseline_size = 0;
    for (generation, budget) in (2_u32..=5).enumerate() {
        let mut fixture = fixture(true, false);
        use_native_pls_phase_profile(&mut fixture, Some(budget));
        give_methods_hpo_four_train_rows(&mut fixture);
        methods_hpo_descriptor_mut(&mut fixture)["trials"] = serde_json::json!(budget);
        if let Some(previous) = &parent {
            methods_hpo_descriptor_mut(&mut fixture)["resume_package_json"] =
                serde_json::json!(serde_json::to_string(previous).unwrap());
        }
        rebuild(&mut fixture);
        fixture.request =
            TrainingRequest::from_json(&serde_json::to_string(&fixture.request).unwrap()).unwrap();
        let mut store = InMemoryArtifactStore::new();
        let outcome = run(
            &fixture,
            Arc::new(CallState::default()),
            &provider(&fixture),
            &mut store,
        )
        .unwrap();
        let state = outcome.native_hpo_resume_state.as_ref().unwrap();
        assert_eq!(state.trial_history_len, budget);
        if let Some(previous) = &parent {
            assert_eq!(
                outcome.execution_bundle.metadata[key],
                serde_json::json!(previous.package_fingerprint)
            );
            let old = previous
                .execution_bundle
                .native_hpo_resume_state
                .as_ref()
                .unwrap();
            assert_eq!(
                state.completed_proposals[..old.completed_proposals.len()],
                old.completed_proposals
            );
            assert_eq!(
                state.terminal_trials[..old.terminal_trials.len()],
                old.terminal_trials
            );
            assert_eq!(
                state.completed_reports[..old.completed_reports.len()],
                old.completed_reports
            );
        } else {
            assert!(!outcome.execution_bundle.metadata.contains_key(key));
        }
        let package = outcome
            .to_portable_predictor_package(
                format!("predictor:chain.{budget}"),
                FittedArtifactMode::PortableRequired,
                ArtifactLoadMode::NativePortable,
            )
            .unwrap();
        let encoded = serde_json::to_string(&package).unwrap();
        assert!(
            !encoded.contains("resume_package_json"),
            "no parent package bytes in durable child"
        );
        if generation == 0 {
            baseline_size = encoded.len();
        }
        assert!(encoded.len() <= baseline_size * (generation + 1),
            "history must grow linearly: {} bytes at generation {generation}, baseline {baseline_size}", encoded.len());
        let parsed = PortablePredictorPackage::from_json(&encoded).unwrap();
        if parent.is_some() {
            let mut tampered = parsed.clone();
            tampered
                .execution_bundle
                .metadata
                .insert(key.into(), serde_json::json!("b".repeat(64)));
            assert!(
                PortablePredictorPackage::from_json(&serde_json::to_string(&tampered).unwrap())
                    .is_err(),
                "the parent identity belongs to the sealed package preimage"
            );
        }
        // Every segment is cold-loadable with fresh native controllers and without
        // a host-sidecar fallback; PREDICT retains the live model's outputs.
        let source = TrainingOutcome::from_json(&serde_json::to_string(&outcome).unwrap()).unwrap();
        let request = replay_request(&source, Phase::Predict);
        let registry = controllers(&fixture, Arc::new(CallState::default()), true);
        let loaded = parsed
            .clone()
            .load_with(|record| panic!("unexpected host-sidecar artifact {}", record.artifact.id))
            .unwrap();
        let replay = execute_loaded_predictor_replay(LoadedPredictorReplayInput {
            predictor: &loaded,
            request: &request,
            outcome_id: format!("replay:chain.{budget}"),
            run_id: RunId::new(format!("run:chain.{budget}")).unwrap(),
            controllers: &registry,
            data_provider: &current_replay_provider(&fixture),
            data_envelopes: &replay_envelopes_for_fixture(&source, &fixture),
            warnings: Vec::new(),
            diagnostics: BTreeMap::new(),
        })
        .unwrap();
        assert_eq!(
            source.outputs[0].predictions[0].sample_ids,
            replay.outputs[0].predictions[0].sample_ids
        );
        for (a, b) in source.outputs[0].predictions[0]
            .values
            .iter()
            .flatten()
            .zip(replay.outputs[0].predictions[0].values.iter().flatten())
        {
            assert!((a - b).abs() < 1e-12, "cold native model prediction drift");
        }
        parent = Some(parsed);
    }
}

#[derive(serde::Deserialize)]
struct FrozenCorePayload {
    path: String,
    bytes: Vec<u8>,
}

#[derive(serde::Deserialize)]
struct FrozenCoreRequest {
    schema_version: u32,
    manifest: serde_json::Value,
    payloads: Vec<FrozenCorePayload>,
}

#[test]
fn frozen_core_oracles_preserve_exact_legacy_members_and_reject_tampering() {
    for (input, version) in [
        (
            include_bytes!("fixtures/methods/legacy_core_oracles/current-core-oracle-input.json")
                .as_slice(),
            "0.4.6",
        ),
        (
            include_bytes!(
                "fixtures/methods/legacy_core_oracles/historical-core-oracle-input.json"
            )
            .as_slice(),
            "0.4.3",
        ),
    ] {
        // Send captured protocol bytes unchanged; do not fit, re-sign or
        // construct a physical manifest using the current DAG implementation.
        let request: FrozenCoreRequest = serde_json::from_slice(input).unwrap();
        assert_eq!(request.schema_version, 1);
        let response = core_transport_roundtrip(input, &request.manifest);
        assert_eq!(response.oracle_version, version);
        assert_eq!(response.writer_reference, response.loaded_reference);
        assert!(response.loaded_is_v2);
        assert!(response.tampered_member_rejected);
        let expected = request
            .payloads
            .into_iter()
            .map(|payload| (payload.path, payload.bytes))
            .collect::<BTreeMap<_, _>>();
        assert_eq!(response.members, expected);
        assert_eq!(
            response.portable_package,
            expected["dagml/portable_predictor_package.json"]
        );
        let package = PortablePredictorPackage::from_json(
            std::str::from_utf8(&response.portable_package).unwrap(),
        )
        .unwrap();
        let outcome = TrainingOutcome::from_json(
            std::str::from_utf8(&expected["dagml/training_outcome.json"]).unwrap(),
        )
        .unwrap();
        assert_eq!(package.training_outcome, outcome.to_reference().unwrap());
        let caches: BundlePredictionCachePayloadSet =
            serde_json::from_slice(&expected["dagml/prediction_cache_payload_set.json"]).unwrap();
        caches
            .validate_against_bundle(&outcome.execution_bundle)
            .unwrap();
        assert!(caches.caches.is_empty());
        if let Some(retained) = &outcome.portable_prediction_caches {
            assert_eq!(
                retained, &caches,
                "frozen owner cache presence stays unchanged"
            );
        }
    }
}

#[derive(serde::Deserialize)]
struct CoreTransportRoundtrip {
    tampered_member_rejected: bool,
    schema_version: u32,
    oracle_package: String,
    oracle_version: String,
    writer_reference: serde_json::Value,
    loaded_reference: serde_json::Value,
    loaded_is_v2: bool,
    members: BTreeMap<String, Vec<u8>>,
    portable_package: Vec<u8>,
}

fn core_transport_roundtrip(input: &[u8], manifest: &serde_json::Value) -> CoreTransportRoundtrip {
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};
    let requires_v3 = manifest["payloads"]["methods"]["n4mm"]
        .as_array()
        .expect("closed native Methods references")
        .iter()
        .any(|reference| reference["format_version"] == serde_json::json!(3));
    let oracle_variable = if requires_v3 {
        "DAG_ML_CURRENT_CORE_ORACLE"
    } else {
        "DAG_ML_HISTORICAL_CORE_ORACLE"
    };
    let binary = std::env::var_os(oracle_variable)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            assert!(!requires_v3,
                "N4MM v3 requires an explicitly qualified current Core oracle via DAG_ML_CURRENT_CORE_ORACLE; historical Core 0.4.3 cannot read this format");
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
                "../../tools/historical-core-oracle/target/debug/dag-ml-historical-core-oracle",
            )
        });
    assert!(
        input.len() <= 16 * 1024 * 1024,
        "trusted fixture exceeds oracle transport bound"
    );
    let mut child = Command::new(&binary)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap_or_else(|error| {
            panic!(
                "configure/build the explicit Core oracle ({oracle_variable}) first; {}: {error}",
                binary.display()
            )
        });
    child.stdin.take().unwrap().write_all(input).unwrap();
    // Drain concurrently so a bounded response cannot deadlock a pipe before wait.
    let stdout = child.stdout.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        stdout
            .take(16 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .unwrap();
        bytes
    });
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if started.elapsed() > Duration::from_secs(30) {
            let _ = child.kill();
            let _ = child.wait();
            panic!("Core oracle exceeded 30 second execution bound");
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    assert!(status.success(), "selected Core oracle failed");
    let output = reader.join().unwrap();
    assert!(
        output.len() <= 16 * 1024 * 1024,
        "historical oracle response exceeds transport bound"
    );
    let response: CoreTransportRoundtrip = serde_json::from_slice(&output).unwrap();
    assert_eq!(response.schema_version, 1);
    assert_eq!(response.oracle_package, "nirs4all");
    assert_eq!(
        response.oracle_version,
        if requires_v3 { "0.4.6" } else { "0.4.3" }
    );
    response
}

use crate::methods::{contracts::*, MethodsPlsController, MethodsRidgeController, MethodsRuntime};
use dag_ml_core::hpo::{
    HpoCategory, HpoCategoryType, HpoCheckpointArtifact, HpoDirection, HpoError, HpoFailure,
    HpoIntermediate, HpoMetric, HpoNativeError, HpoNativeParameterKind, HpoOptimizerConfig,
    HpoParameter, HpoPruner, HpoResult, HpoSampler, HpoSearchSpace, HpoStudyBinding,
    HpoStudyConfig, HpoTrial, HpoTrialParameter, HpoTrialStatus, HPO_CHECKPOINT_SCHEMA_VERSION,
    HPO_MANIFEST_SCHEMA_VERSION,
};
use dag_ml_core::{hpo::MAX_HPO_CHECKPOINT_BYTES, parse_typed_json};
use dag_ml_core::{
    FoldSet, InMemoryLineageRecorder, RefitStrategy, ScoreSet, SelectionPolicy,
    TrainingInfluenceKind, TrainingInfluenceManifest,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MethodsHpoControllerManifest {
    pub schema_version: u32,
    pub binding: HpoStudyBinding,
}

impl MethodsHpoControllerManifest {
    pub fn validate(&self) -> HpoResult<()> {
        if self.schema_version != HPO_MANIFEST_SCHEMA_VERSION {
            return Err(HpoError::InvalidManifest {
                reason: format!(
                    "unsupported schema_version {}; expected {HPO_MANIFEST_SCHEMA_VERSION}",
                    self.schema_version
                ),
            });
        }
        self.binding.validate()
    }
}

fn methods_abi_identity(config: &HpoStudyConfig) -> HpoResult<String> {
    if config.backend_abi.trim().is_empty() {
        return Err(HpoError::InvalidManifest {
            reason: "Methods ABI identity must be supplied by the native controller".to_string(),
        });
    }
    Ok(config.backend_abi.clone())
}
/// Normalize both sides of a native-ledger comparison through the same strict
/// JSON/TCV1 preimage.  The opaque N4MOPT checkpoint is an independent native
/// serializer; it can restore a binary64 score one ULP away from the Rust JSON
/// spelling without changing any optimizer decision.  Everything except a
/// score remains byte-for-byte structural evidence; score comparisons are
/// deliberately limited to one ULP below.
fn canonical_hpo_terminal_ledger(trials: Vec<HpoTrial>) -> dag_ml_core::Result<Vec<HpoTrial>> {
    let json = serde_json::to_string(&trials)?;
    parse_typed_json(&json).map_err(|error| {
        dag_ml_core::DagMlError::RuntimeValidation(format!(
            "native Methods HPO terminal ledger has no strict TCV1 JSON preimage: {error}"
        ))
    })?;
    Ok(serde_json::from_str(&json)?)
}

fn scores_within_one_ulp(left: f64, right: f64) -> bool {
    if left == right {
        return true;
    }
    if !left.is_finite() || !right.is_finite() {
        return false;
    }
    let ordered = |value: f64| {
        let bits = value.to_bits();
        if bits & (1_u64 << 63) != 0 {
            (!bits) as i128
        } else {
            (bits | (1_u64 << 63)) as i128
        }
    };
    (ordered(left) - ordered(right)).abs() <= 1
}

fn optional_scores_within_one_ulp(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => scores_within_one_ulp(left, right),
        (None, None) => true,
        _ => false,
    }
}

fn hpo_terminal_trials_match(native: &[HpoTrial], persisted: &[HpoTrial]) -> bool {
    native.len() == persisted.len()
        && native.iter().zip(persisted).all(|(native, persisted)| {
            native.id == persisted.id
                && native.ask_sequence == persisted.ask_sequence
                && native.terminal_sequence == persisted.terminal_sequence
                && native.parameters == persisted.parameters
                && native.parameter_order == persisted.parameter_order
                && native.status == persisted.status
                && optional_scores_within_one_ulp(native.score, persisted.score)
                && native.rung == persisted.rung
                && native.duration == persisted.duration
                && native.failure == persisted.failure
                && native.intermediates.len() == persisted.intermediates.len()
                && native
                    .intermediates
                    .iter()
                    .zip(&persisted.intermediates)
                    .all(|(native, persisted)| {
                        native.sequence == persisted.sequence
                            && native.step == persisted.step
                            && native.should_prune == persisted.should_prune
                            && scores_within_one_ulp(native.score, persisted.score)
                    })
        })
}

/// The native optimizer's incumbent, retaining the score returned by its
/// `best` call rather than re-deriving it from a lossy projection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HpoBestTrial {
    pub trial: HpoTrial,
    pub score: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case", deny_unknown_fields)]
pub enum HpoEvent {
    Asked {
        trial_id: i64,
    },
    Intermediate {
        trial_id: i64,
        step: i32,
        score: f64,
        should_prune: bool,
    },
    Terminal {
        trial_id: i64,
        status: HpoTrialStatus,
        score: Option<f64>,
        failure: Option<HpoFailure>,
    },
}

/// Explicit evaluator boundary. It exposes DAG-ML's real ownership primitives,
/// not marker enums; the optimizer cannot manufacture folds, scores, lineage,
/// a selection decision, or a refit. Native finetuning remains selection-only.
pub struct HpoEvaluationBoundary<'a> {
    pub folds: &'a FoldSet,
    pub influence: &'a TrainingInfluenceManifest,
    pub lineage: &'a mut InMemoryLineageRecorder,
    pub scores: &'a mut ScoreSet,
    pub selection: &'a SelectionPolicy,
    pub refit_strategy: Option<RefitStrategy>,
}

impl HpoEvaluationBoundary<'_> {
    pub fn validate(&self) -> HpoResult<()> {
        self.folds
            .validate()
            .map_err(|error| HpoError::Evaluation {
                reason: error.to_string(),
            })?;
        self.scores
            .validate()
            .map_err(|error| HpoError::Evaluation {
                reason: error.to_string(),
            })?;
        self.selection
            .validate()
            .map_err(|error| HpoError::Evaluation {
                reason: error.to_string(),
            })?;
        self.influence
            .validate()
            .map_err(|error| HpoError::Evaluation {
                reason: error.to_string(),
            })?;
        if !self
            .influence
            .entries
            .iter()
            .any(|entry| entry.kind == TrainingInfluenceKind::HpoSelection)
        {
            return Err(HpoError::Evaluation {
                reason: "training influence manifest has no hpo_selection entry".to_string(),
            });
        }
        Ok(())
    }
}

pub trait HpoEvaluator {
    fn evaluate(
        &mut self,
        trial: &HpoTrial,
        boundary: &mut HpoEvaluationBoundary<'_>,
    ) -> HpoResult<HpoTerminal>;

    /// Override when evaluation has epochs/resources to report. The default
    /// preserves simple evaluators while allowing native pruning to be decided
    /// by Methods during the trial rather than after a leaked final score.
    fn evaluate_with_reporter(
        &mut self,
        trial: &HpoTrial,
        boundary: &mut HpoEvaluationBoundary<'_>,
        _reporter: &mut dyn HpoIntermediateReporter,
    ) -> HpoResult<HpoTerminal> {
        self.evaluate(trial, boundary)
    }
}

pub trait HpoIntermediateReporter {
    fn report(&mut self, step: i32, score: f64) -> HpoResult<HpoReportOutcome>;
}

#[derive(Clone, Debug, PartialEq)]
pub enum HpoReportOutcome {
    Continue,
    Pruned(HpoTrial),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum HpoTerminal {
    Completed { score: f64 },
    Failed { failure: HpoFailure },
    Pruned { failure: HpoFailure },
    Cancelled { failure: HpoFailure },
}

#[derive(Clone, Debug, PartialEq)]
pub struct HpoBatch {
    pub trials: Vec<HpoTrial>,
    pub native_error: Option<HpoNativeError>,
}

fn payload_sha256(payload: &[u8]) -> String {
    format!("{:x}", Sha256::digest(payload))
}
fn methods_checkpoint(
    binding: HpoStudyBinding,
    backend_abi: String,
    opaque_payload: Vec<u8>,
) -> HpoResult<HpoCheckpointArtifact> {
    let value = HpoCheckpointArtifact {
        schema_version: HPO_CHECKPOINT_SCHEMA_VERSION,
        artifact_kind: N4MOPT_ARTIFACT_KIND.to_string(),
        format: N4MOPT_FORMAT.to_string(),
        abi_major: METHODS_ABI_MAJOR,
        abi_min_minor: METHODS_N4MOPT_MIN_ABI_MINOR,
        binding,
        backend_abi,
        payload_sha256: payload_sha256(&opaque_payload),
        opaque_payload,
    };
    value.validate()?;
    Ok(value)
}

/// Factory controller for the native optimizer.  It is deliberately distinct
/// from the PLS model controller: only this registered tuner controller may
/// create the thread-affine `MethodsHpoStudy` used by training.
pub struct MethodsHpoController {
    id: dag_ml_core::ControllerId,
    _runtime: MethodsRuntime,
}

impl MethodsHpoController {
    pub fn new(id: dag_ml_core::ControllerId, runtime: MethodsRuntime) -> Self {
        Self {
            id,
            _runtime: runtime,
        }
    }
}

impl dag_ml_core::runtime::RuntimeController for MethodsHpoController {
    fn admit_native_hpo(
        &self,
        plan: &dag_ml_core::ExecutionPlan,
        operation: &serde_json::Value,
    ) -> dag_ml_core::Result<()> {
        use dag_ml_core::DagMlError;
        let descriptor: dag_ml_core::training_runtime::NativeHpoDescriptor =
            serde_json::from_value(operation.clone())?;
        let target = plan
            .node_plans
            .get(&descriptor.target_node_id)
            .ok_or_else(|| DagMlError::RuntimeValidation("native HPO target is absent".into()))?;
        if descriptor.schema_version == 1
            && target.controller_id.as_str() != crate::methods::METHODS_PLS_CONTROLLER_ID
        {
            return Err(DagMlError::RuntimeValidation(format!(
                "native Methods HPO target `{}` must resolve to `{}`; host/plugin model controllers are refused",
                descriptor.target_node_id,
                crate::methods::METHODS_PLS_CONTROLLER_ID,
            )));
        }

        if matches!(descriptor.schema_version, 2 | 3) {
            use crate::methods::contracts::phase_controls::*;
            if descriptor.native_profile.as_deref() != Some(METHODS_PLS_ROLE_PROFILE)
                || target.controller_id.as_str() != METHODS_NATIVE_REGRESSION_CONTROLLER
            {
                return Err(DagMlError::RuntimeValidation("native Methods HPOv2 requires the explicit closed PLS RolePipeline profile/controller".into()));
            }
            validate_native_pls_phase_plan(plan)?;
            validate_native_pls_hpo_space(
                &descriptor.study.search_space,
                &descriptor.parameter_paths,
            )?;
            let parsed = NativePlsRoleParams::from_params(&target.params)?;
            if parsed.phase_controls.as_ref().is_some_and(|p| {
                p.train_params
                    .keys()
                    .any(|key| descriptor.parameter_paths.contains_key(key))
            }) {
                return Err(DagMlError::RuntimeValidation("native PLS train/search parameter ownership collision before optimizer/data access".into()));
            }

            if descriptor.schema_version == 3 {
                if let Some(json) = descriptor.resume_package_json.as_deref() {
                    let state = dag_ml_core::replay::native_fold_hpo_state_from_package_json(json)?;
                    validate_methods_fold_studies(&state)?;
                }
            }
            return Ok(());
        }
        let graph_node = plan
            .graph_plan
            .graph
            .nodes
            .iter()
            .find(|node| node.id == descriptor.target_node_id)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation("native HPO graph target is absent".into())
            })?;
        let portable_pls = graph_node
            .operator
            .as_ref()
            .and_then(serde_json::Value::as_str)
            .is_some_and(|operator| operator.eq_ignore_ascii_case("pls"));
        if !portable_pls {
            return Err(DagMlError::RuntimeValidation(format!(
                "native Methods HPO v1 supports only a portable `pls` target; `{}` is not one",
                descriptor.target_node_id
            )));
        }
        // This is an intentionally narrow portable projection.  The Methods PLS
        // controller and its execution-local tuner session can attest only the
        // direct `n_components` model parameter today; accepting an arbitrary
        // native search space here would create variants whose parameter effects
        // cannot be proven in the normal scheduler task/lineage path.
        let [dag_ml_core::hpo::HpoParameter::Int {
            name,
            low,
            high,
            step,
            log,
        }] = descriptor.study.search_space.parameters.as_slice()
        else {
            return Err(DagMlError::RuntimeValidation(
            "native Methods HPO v1 supports exactly one integer `n_components` search parameter"
                .to_string(),
        ));
        };
        if name != "n_components" || *low != 1 || *high != 3 || *step != 1 || *log {
            return Err(DagMlError::RuntimeValidation(
            "native Methods HPO v1 requires active `n_components` integer bounds 1..=3, step=1, log=false"
                .to_string(),
        ));
        }
        if descriptor.parameter_paths
            != BTreeMap::from([("n_components".to_string(), "n_components".to_string())])
        {
            return Err(DagMlError::RuntimeValidation(
                "native Methods HPO v1 requires parameter_paths {`n_components`: `n_components`}"
                    .to_string(),
            ));
        }
        Ok(())
    }

    fn controller_id(&self) -> &dag_ml_core::ControllerId {
        &self.id
    }

    fn invoke(
        &self,
        task: &dag_ml_core::runtime::NodeTask,
    ) -> dag_ml_core::Result<dag_ml_core::runtime::NodeResult> {
        Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
            "Methods HPO controller `{}` is training-owned and cannot execute graph task `{}` directly",
            self.id, task.node_plan.node_id
        )))
    }

    fn create_tuner_session(
        &self,
        task: &dag_ml_core::runtime::RuntimeHpoCampaignTask,
        context: &dag_ml_core::runtime::RuntimeHpoExecutionContext,
    ) -> dag_ml_core::Result<Box<dyn dag_ml_core::runtime::RuntimeTunerSession>> {
        if task.operation_id != context.operation_id
            || task.controller_id != context.controller_id
            || task.target_node_id != context.target_node_id
            || context.study.controller_id != self.id.as_str()
        {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "Methods HPO tuner task/context identity mismatch".to_string(),
            ));
        }
        if let Some(profile) = &context.portable_profile {
            if task.target_controller_id.as_str()
                != crate::methods::METHODS_NATIVE_REGRESSION_CONTROLLER
            {
                return Err(dag_ml_core::DagMlError::RuntimeValidation(
                    "runtime HPO portable profile/target controller mismatch".into(),
                ));
            }
            if profile != crate::methods::METHODS_PLS_ROLE_PROFILE {
                return Err(dag_ml_core::DagMlError::RuntimeValidation(
                    "unsupported native Methods HPO profile".into(),
                ));
            }
            crate::methods::contracts::phase_controls::validate_native_pls_hpo_space(
                &context.study.search_space,
                &context.parameter_paths,
            )?;
        }
        let study = if let Some(checkpoint) = &context.resume_checkpoint {
            MethodsHpoStudy::restore(context.study.clone(), checkpoint)
        } else {
            MethodsHpoStudy::create(context.study.clone())
        }
        .map_err(|error| {
            dag_ml_core::DagMlError::RuntimeValidation(format!(
                "cannot create controller-owned native Methods HPO study: {error}"
            ))
        })?;
        if context.resume_checkpoint.is_some() {
            let mut native = study.trials().map_err(|error| {
                dag_ml_core::DagMlError::RuntimeValidation(format!(
                    "cannot attest restored native Methods HPO ledger: {error}"
                ))
            })?;
            native.sort_by_key(|trial| trial.id);
            let native = canonical_hpo_terminal_ledger(native)?;
            let persisted = canonical_hpo_terminal_ledger(
                context
                    .resume_terminal_trials
                    .iter()
                    .map(|snapshot| snapshot.trial.clone())
                    .collect(),
            )?;
            if !hpo_terminal_trials_match(&native, &persisted) {
                return Err(dag_ml_core::DagMlError::RuntimeValidation(
                    "restored native Methods HPO ledger does not exactly match persisted terminal evidence"
                        .to_string(),
                ));
            }
        }
        Ok(Box::new(MethodsHpoSession {
            study,
            context: context.clone(),
            controller_id: self.id.clone(),
        }))
    }
}

struct MethodsHpoSession {
    study: MethodsHpoStudy,
    context: dag_ml_core::runtime::RuntimeHpoExecutionContext,
    controller_id: dag_ml_core::ControllerId,
}

impl dag_ml_core::runtime::RuntimeTunerSession for MethodsHpoSession {
    fn trial_history_len(&self) -> dag_ml_core::Result<u32> {
        let count = self
            .study
            .trials()
            .map_err(|error| dag_ml_core::DagMlError::RuntimeValidation(error.to_string()))?
            .len();
        u32::try_from(count).map_err(|_| {
            dag_ml_core::DagMlError::RuntimeValidation(
                "native Methods HPO trial history exceeds u32 budget".to_string(),
            )
        })
    }

    fn ask(&mut self) -> dag_ml_core::Result<Option<dag_ml_core::runtime::RuntimeHpoProposal>> {
        let portable = self.context.portable_profile.as_deref()
            == Some(crate::methods::METHODS_PLS_ROLE_PROFILE);
        if !portable
            && (self.context.study.search_space.parameters.len() != 1
                || self.context.parameter_paths.len() != 1
                || self.context.parameter_paths.get("n_components")
                    != Some(&"n_components".to_string())
                || !matches!(self.context.study.search_space.parameters.first(), Some(HpoParameter::Int { name, low: 1, high: 3, step: 1, log: false }) if name == "n_components"))
        {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "Methods HPO v1 accepts only active integer n_components=1..3 mapped directly to the target model".to_string(),
            ));
        }
        let trial = self
            .study
            .ask()
            .map_err(|error| dag_ml_core::DagMlError::RuntimeValidation(error.to_string()))?;
        let proposal = (|| {
            if portable {
                let mut overrides = BTreeMap::new();
                for name in self.context.parameter_paths.keys() {
                    let p = trial.parameters.get(name).ok_or_else(|| {
                        dag_ml_core::DagMlError::RuntimeValidation(
                            "native HPOv2 omitted an active axis".into(),
                        )
                    })?;
                    if !p.active {
                        return Err(dag_ml_core::DagMlError::RuntimeValidation(
                            "native HPOv2 axis inactive".into(),
                        ));
                    }
                    let value = match name.as_str() {
                        "n_components"
                            if p.integer
                                && p.value.fract() == 0.0
                                && (1.0..=3.0).contains(&p.value) =>
                        {
                            serde_json::json!(p.value as i64)
                        }
                        "scale"
                            if p.native_kind == Some(HpoNativeParameterKind::Categorical)
                                && p.category_type == Some(HpoCategoryType::Boolean)
                                && matches!(p.category_index, Some(0 | 1)) =>
                        {
                            serde_json::json!(p.category_index == Some(1))
                        }
                        _ => {
                            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                                "native HPOv2 emitted an invalid typed PLS control".into(),
                            ))
                        }
                    };
                    overrides.insert(name.clone(), value);
                }
                let mut variant = self.context.base_variant.clone();
                variant.choices.insert(
                    "native_hpo".into(),
                    dag_ml_core::generation::GenerationChoice {
                        label: format!("trial:{}", trial.id),
                        value: serde_json::json!({"trial_id":trial.id}),
                        param_overrides: vec![dag_ml_core::generation::GenerationParamOverride {
                            node_id: self.context.target_node_id.clone(),
                            params: overrides,
                        }],
                        active_subsequence: None,
                    },
                );
                variant.variant_id =
                    dag_ml_core::VariantId::new(match &self.context.proposal_namespace {
                        Some(namespace) => format!("hpo:scope:{namespace}:trial:{}", trial.id),
                        None => format!("hpo:trial:{}", trial.id),
                    })?;
                variant.fingerprint = if let Some(namespace) = &self.context.proposal_namespace {
                    dag_ml_core::campaign::stable_json_fingerprint(&(
                        self.context.base_variant.fingerprint.as_str(),
                        namespace,
                        &variant.choices,
                        trial.id,
                    ))?
                } else {
                    dag_ml_core::campaign::stable_json_fingerprint(&(
                        self.context.base_variant.fingerprint.as_str(),
                        &variant.choices,
                        trial.id,
                    ))?
                };
                return Ok(Some(dag_ml_core::runtime::RuntimeHpoProposal {
                    trial_id: trial.id,
                    variant,
                }));
            }
            let parameter = trial.parameters.get("n_components").ok_or_else(|| {
                dag_ml_core::DagMlError::RuntimeValidation(
                    "native Methods HPO trial omitted active n_components".to_string(),
                )
            })?;
            if !parameter.active
                || !parameter.integer
                || parameter.value.fract() != 0.0
                || !(1.0..=3.0).contains(&parameter.value)
            {
                return Err(dag_ml_core::DagMlError::RuntimeValidation(
                    "native Methods HPO emitted invalid n_components outside V1 integer bounds"
                        .to_string(),
                ));
            }
            let mut variant = self.context.base_variant.clone();
            variant.choices.insert(
                "native_hpo".to_string(),
                dag_ml_core::generation::GenerationChoice {
                    label: format!("trial:{}", trial.id),
                    value: serde_json::json!({"trial_id": trial.id}),
                    param_overrides: vec![dag_ml_core::generation::GenerationParamOverride {
                        node_id: self.context.target_node_id.clone(),
                        params: BTreeMap::from([(
                            "n_components".to_string(),
                            serde_json::json!(parameter.value as i64),
                        )]),
                    }],
                    active_subsequence: None,
                },
            );
            variant.variant_id = dag_ml_core::VariantId::new(format!("hpo:trial:{}", trial.id))
                .map_err(|error| dag_ml_core::DagMlError::RuntimeValidation(error.to_string()))?;
            variant.fingerprint = dag_ml_core::campaign::stable_json_fingerprint(&(
                self.context.base_variant.fingerprint.as_str(),
                &variant.choices,
                trial.id,
            ))?;
            Ok(Some(dag_ml_core::runtime::RuntimeHpoProposal {
                trial_id: trial.id,
                variant,
            }))
        })();
        if let Err(error) = &proposal {
            self.study
                .tell(
                    trial.id,
                    HpoTerminal::Failed {
                        failure: HpoFailure {
                            code: "DAGML_INVALID_PROPOSAL".into(),
                            message: error.to_string(),
                            retryable: false,
                        },
                    },
                )
                .map_err(|terminal_error| {
                    dag_ml_core::DagMlError::RuntimeValidation(format!(
                "{error}; also failed to terminalize rejected native proposal: {terminal_error}"
            ))
                })?;
        }
        proposal
    }

    fn report_intermediate(
        &mut self,
        value: dag_ml_core::runtime::RuntimeHpoIntermediate,
    ) -> dag_ml_core::Result<dag_ml_core::runtime::RuntimeHpoIntermediateOutcome> {
        let pruned = self
            .study
            .report_intermediate(value.trial_id, value.step, value.score)
            .map_err(|error| dag_ml_core::DagMlError::RuntimeValidation(error.to_string()))?;
        Ok(if pruned {
            dag_ml_core::runtime::RuntimeHpoIntermediateOutcome::Pruned
        } else {
            dag_ml_core::runtime::RuntimeHpoIntermediateOutcome::Continue
        })
    }

    fn tell(
        &mut self,
        trial_id: i64,
        terminal: dag_ml_core::runtime::RuntimeHpoTerminal,
    ) -> dag_ml_core::Result<()> {
        let terminal = match terminal {
            dag_ml_core::runtime::RuntimeHpoTerminal::Completed { score } => {
                HpoTerminal::Completed { score }
            }
            dag_ml_core::runtime::RuntimeHpoTerminal::Failed { failure } => HpoTerminal::Failed {
                failure: HpoFailure {
                    code: failure.code,
                    message: failure.message,
                    retryable: failure.retryable,
                },
            },
        };
        self.study
            .tell(trial_id, terminal)
            .map_err(|error| dag_ml_core::DagMlError::RuntimeValidation(error.to_string()))?;
        Ok(())
    }

    fn checkpoint(&self) -> dag_ml_core::Result<HpoCheckpointArtifact> {
        let checkpoint = self.study.save_checkpoint().map_err(|error| {
            dag_ml_core::DagMlError::RuntimeValidation(format!(
                "cannot save native Methods HPO checkpoint: {error}"
            ))
        })?;
        checkpoint.validate().map_err(|error| {
            dag_ml_core::DagMlError::RuntimeValidation(format!(
                "invalid native Methods HPO checkpoint: {error}"
            ))
        })?;
        if checkpoint.binding.controller_id != self.controller_id.as_str()
            || checkpoint.binding.controller_id != self.context.study.controller_id
            || checkpoint.binding.study_id != self.context.study.study_id
            || checkpoint.backend_abi != self.context.study.backend_abi
        {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "native Methods HPO checkpoint binding/ABI does not match its scheduler context"
                    .to_string(),
            ));
        }
        Ok(checkpoint)
    }

    fn incumbent(
        &self,
        variants: &BTreeMap<i64, dag_ml_core::VariantId>,
    ) -> dag_ml_core::Result<Option<dag_ml_core::runtime::RuntimeHpoIncumbent>> {
        let Some(best) = self.study.best().map_err(|error| {
            dag_ml_core::DagMlError::RuntimeValidation(format!(
                "cannot read native Methods HPO incumbent: {error}"
            ))
        })?
        else {
            return Ok(None);
        };
        let score = if let Some(persisted) = self
            .context
            .resume_terminal_trials
            .iter()
            .find(|snapshot| snapshot.trial.id == best.trial.id)
        {
            let native = canonical_hpo_terminal_ledger(vec![best.trial.clone()])?;
            let prior = canonical_hpo_terminal_ledger(vec![persisted.trial.clone()])?;
            if !hpo_terminal_trials_match(&native, &prior) {
                return Err(dag_ml_core::DagMlError::RuntimeValidation(
                    "native Methods HPO incumbent does not match persisted terminal evidence"
                        .to_string(),
                ));
            }
            persisted.trial.score.ok_or_else(|| {
                dag_ml_core::DagMlError::RuntimeValidation(
                    "persisted Methods HPO incumbent has no terminal score".to_string(),
                )
            })?
        } else {
            best.score
        };
        let variant_id = variants.get(&best.trial.id).cloned().ok_or_else(|| {
            dag_ml_core::DagMlError::RuntimeValidation(
                "native Methods HPO best() returned a trial without scheduler variant identity"
                    .to_string(),
            )
        })?;
        Ok(Some(dag_ml_core::runtime::RuntimeHpoIncumbent {
            trial_id: best.trial.id,
            score,
            metric: self.context.selection.metric.name().to_string(),
            direction: self.context.selection.direction,
            variant_id,
        }))
    }

    fn terminal_trial_snapshots(
        &self,
        variants: &BTreeMap<i64, dag_ml_core::VariantId>,
    ) -> dag_ml_core::Result<Vec<dag_ml_core::runtime::RuntimeHpoTerminalSnapshot>> {
        let mut trials = self.study.trials().map_err(|error| {
            dag_ml_core::DagMlError::RuntimeValidation(format!(
                "cannot read native Methods HPO terminal ledger: {error}"
            ))
        })?;
        trials.sort_by_key(|trial| trial.id);
        if trials.iter().any(|trial| {
            !matches!(
                trial.status,
                HpoTrialStatus::Completed | HpoTrialStatus::Pruned | HpoTrialStatus::Failed
            )
        }) {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "native Methods HPO trial ledger contains a non-terminal trial".to_string(),
            ));
        }
        let persisted_by_id = self
            .context
            .resume_terminal_trials
            .iter()
            .map(|snapshot| (snapshot.trial.id, snapshot))
            .collect::<BTreeMap<_, _>>();
        trials
            .into_iter()
            .map(|trial| {
                if let Some(persisted) = persisted_by_id.get(&trial.id) {
                    let native = canonical_hpo_terminal_ledger(vec![trial])?;
                    let prior = canonical_hpo_terminal_ledger(vec![persisted.trial.clone()])?;
                    if !hpo_terminal_trials_match(&native, &prior) {
                        return Err(dag_ml_core::DagMlError::RuntimeValidation(
                            "restored native Methods HPO trial does not match persisted terminal evidence"
                                .to_string(),
                        ));
                    }
                    return Ok((*persisted).clone());
                }
                Ok(dag_ml_core::runtime::RuntimeHpoTerminalSnapshot {
                    variant_id: variants.get(&trial.id).cloned(),
                    trial,
                })
            })
            .collect()
    }
}

/// Register every controller of [`methods_native_controller_ids`] for one
/// invocation. The registry is preflighted, so a duplicate id cannot leave a
/// half-registered Methods runtime behind.
pub fn register_methods(
    registry: &mut dag_ml_core::runtime::RuntimeControllerRegistry,
    runtime: MethodsRuntime,
) -> dag_ml_core::Result<()> {
    register_methods_with_operands(registry, runtime, Default::default())
}

/// Register the same controller set with binding-keyed provider storage.
pub fn register_methods_with_operands(
    registry: &mut dag_ml_core::runtime::RuntimeControllerRegistry,
    runtime: MethodsRuntime,
    operands: crate::methods::MethodsOperandBindings,
) -> dag_ml_core::Result<()> {
    register_methods_for_graph(registry, runtime, operands, None).map(drop)
}

/// Register the same controller set for the joins of one signed graph.
pub(crate) fn register_methods_for_graph(
    registry: &mut dag_ml_core::runtime::RuntimeControllerRegistry,
    runtime: MethodsRuntime,
    operands: crate::methods::MethodsOperandBindings,
    graph: Option<&dag_ml_core::GraphSpec>,
) -> dag_ml_core::Result<crate::methods::FeatureStore> {
    for controller_id in methods_native_controller_ids() {
        if registry.get(&controller_id).is_some() {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
                "duplicate runtime controller `{controller_id}`"
            )));
        }
    }
    registry.register(Box::new(MethodsPlsController::new(runtime.clone())))?;
    registry.register(Box::new(MethodsRidgeController::new(runtime.clone())))?;
    registry.register(Box::new(
        crate::methods::MethodsNativeRegressionController::new(runtime.clone()),
    ))?;
    crate::methods::register_host_feature_store(registry, runtime, operands, None, None, graph)
}

/// Register the complete native Methods controller set for one process.
///
/// The caller supplies the already-configured runtime and the controller id
/// attested by its native HPO campaign.  Registration is preflighted before
/// mutating the registry, so a duplicate id cannot leave a half-registered
/// Methods runtime behind.  No study, model, or artifact handle is created by
/// this operation.
pub fn register_methods_runtime_controllers(
    registry: &mut dag_ml_core::runtime::RuntimeControllerRegistry,
    hpo_controller_id: dag_ml_core::ControllerId,
    runtime: MethodsRuntime,
) -> dag_ml_core::Result<()> {
    register_methods_runtime_with_operands(registry, hpo_controller_id, runtime, Default::default())
}

/// As `register_methods_runtime_controllers`, preserving provider inputs for
/// the estimator nodes in a campaign with an HPO companion.
pub fn register_methods_runtime_with_operands(
    registry: &mut dag_ml_core::runtime::RuntimeControllerRegistry,
    hpo_controller_id: dag_ml_core::ControllerId,
    runtime: MethodsRuntime,
    operands: crate::methods::MethodsOperandBindings,
) -> dag_ml_core::Result<()> {
    if methods_native_controller_ids().contains(&hpo_controller_id) {
        return Err(dag_ml_core::DagMlError::RuntimeValidation(
            "Methods HPO controller id must differ from the native Methods model and estimator controller ids"
                .to_string(),
        ));
    }
    if registry.get(&hpo_controller_id).is_some() {
        return Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
            "duplicate runtime controller `{hpo_controller_id}`"
        )));
    }
    register_methods_with_operands(registry, runtime.clone(), operands)?;
    registry.register(Box::new(MethodsHpoController::new(
        hpo_controller_id,
        runtime,
    )))
}

mod native {
    use super::*;
    use n4m::{
        Category, Direction, Error, ErrorKind, Optimizer, OptimizerOptions, Pruner, Sampler,
        SearchSpace, TrialError, TrialSnapshot, TrialStatus,
    };

    pub(super) struct MethodsHpoStudy {
        manifest: MethodsHpoControllerManifest,
        backend_abi: String,
        _context: n4m::Context,
        optimizer: Optimizer,
        events: Vec<HpoEvent>,
    }

    // This adapter preserves the direct reporter lifecycle for the official
    // binding's focused native tests; production scheduler operation uses the
    // explicit RuntimeTunerSession bridge below instead.
    #[allow(dead_code)]
    struct MethodsHpoReporter<'a> {
        study: &'a mut MethodsHpoStudy,
        trial_id: i64,
        pruned: Option<HpoTrial>,
    }

    impl HpoIntermediateReporter for MethodsHpoReporter<'_> {
        fn report(&mut self, step: i32, score: f64) -> HpoResult<HpoReportOutcome> {
            if self.pruned.is_some() {
                return Err(HpoError::InvalidTrial {
                    reason: "cannot report after native pruning terminalized the trial".to_string(),
                });
            }
            if self.study.report_intermediate(self.trial_id, step, score)? {
                let snapshot = self.study.snapshot_for(self.trial_id)?;
                if snapshot.status != HpoTrialStatus::Pruned {
                    return Err(HpoError::InvalidTrial {
                        reason: "native pruner returned true without a PRUNED snapshot".to_string(),
                    });
                }
                self.pruned = Some(snapshot.clone());
                return Ok(HpoReportOutcome::Pruned(snapshot));
            }
            Ok(HpoReportOutcome::Continue)
        }
    }

    impl MethodsHpoStudy {
        pub(super) fn create(config: HpoStudyConfig) -> HpoResult<Self> {
            let backend_abi = methods_abi_identity(&config)?;
            let fingerprint = config.search_space.fingerprint()?;
            let optimizer_fingerprint = config.optimizer.fingerprint()?;
            let manifest = MethodsHpoControllerManifest {
                schema_version: HPO_MANIFEST_SCHEMA_VERSION,
                binding: HpoStudyBinding {
                    controller_id: config.controller_id,
                    study_id: config.study_id,
                    search_space_fingerprint: fingerprint,
                    optimizer_fingerprint,
                },
            };
            manifest.validate()?;
            let context =
                n4m::Context::new().map_err(|error| native_error("context_create", error))?;
            let native_space = create_space(&config.search_space)?;
            let options = create_options(&config.optimizer);
            let optimizer = Optimizer::new(&context, &native_space, &options)
                .map_err(|error| native_error("optimizer_create", error))?;
            Ok(Self {
                manifest,
                backend_abi,
                _context: context,
                optimizer,
                events: Vec::new(),
            })
        }
        pub(super) fn restore(
            config: HpoStudyConfig,
            checkpoint: &HpoCheckpointArtifact,
        ) -> HpoResult<Self> {
            let backend_abi = methods_abi_identity(&config)?;
            let fingerprint = config.search_space.fingerprint()?;
            let optimizer_fingerprint = config.optimizer.fingerprint()?;
            let binding = HpoStudyBinding {
                controller_id: config.controller_id,
                study_id: config.study_id,
                search_space_fingerprint: fingerprint,
                optimizer_fingerprint,
            };
            checkpoint.validate()?;
            validate_methods_checkpoint(checkpoint)?;
            if checkpoint.binding != binding || checkpoint.backend_abi != backend_abi {
                return Err(HpoError::CheckpointBindingMismatch {
                    reason: "study/search-space or Methods ABI differs from checkpoint".to_string(),
                });
            }
            // The official binding performs the N4MOPT envelope preflight and
            // native decoder is the final validator; no local decoder exists.
            let context =
                n4m::Context::new().map_err(|error| native_error("context_create", error))?;
            let optimizer = Optimizer::load_n4mopt(&context, &checkpoint.opaque_payload)
                .map_err(|error| native_error("load_n4mopt", error))?;
            Ok(Self {
                manifest: MethodsHpoControllerManifest {
                    schema_version: HPO_MANIFEST_SCHEMA_VERSION,
                    binding,
                },
                backend_abi,
                _context: context,
                optimizer,
                events: Vec::new(),
            })
        }
        #[allow(dead_code)]
        pub fn manifest(&self) -> &MethodsHpoControllerManifest {
            &self.manifest
        }
        #[allow(dead_code)]
        pub fn events(&self) -> &[HpoEvent] {
            &self.events
        }
        pub fn ask(&mut self) -> HpoResult<HpoTrial> {
            let id = self
                .optimizer
                .ask()
                .and_then(|trial| trial.id())
                .map_err(|error| native_error("ask", error))?;
            let trial = self.snapshot_for(id)?;
            self.events.push(HpoEvent::Asked { trial_id: trial.id });
            Ok(trial)
        }
        #[allow(dead_code)]
        pub fn ask_batch(&mut self, count: i32) -> HpoResult<HpoBatch> {
            match self.optimizer.ask_batch(count) {
                Ok(native_trials) => {
                    let ids = native_trials
                        .iter()
                        .map(|trial| {
                            trial
                                .id()
                                .map_err(|error| native_error("trial_get_id", error))
                        })
                        .collect::<HpoResult<Vec<_>>>()?;
                    let trials = ids
                        .into_iter()
                        .map(|id| self.snapshot_for(id))
                        .collect::<HpoResult<Vec<_>>>()?;
                    for trial in &trials {
                        self.events.push(HpoEvent::Asked { trial_id: trial.id });
                    }
                    Ok(HpoBatch {
                        trials,
                        native_error: None,
                    })
                }
                Err(n4m::AskBatchError::Partial {
                    error,
                    trials: native_trials,
                }) => {
                    let ids = native_trials
                        .iter()
                        .map(|trial| {
                            trial
                                .id()
                                .map_err(|error| native_error("trial_get_id", error))
                        })
                        .collect::<HpoResult<Vec<_>>>()?;
                    let trials = ids
                        .into_iter()
                        .map(|id| self.snapshot_for(id))
                        .collect::<HpoResult<Vec<_>>>()?;
                    for trial in &trials {
                        self.events.push(HpoEvent::Asked { trial_id: trial.id });
                    }
                    Ok(HpoBatch {
                        trials,
                        native_error: Some(to_native_error(error)),
                    })
                }
                Err(n4m::AskBatchError::Error(error)) => Err(native_error("ask_batch", error)),
            }
        }
        pub fn report_intermediate(
            &mut self,
            trial_id: i64,
            step: i32,
            score: f64,
        ) -> HpoResult<bool> {
            if !score.is_finite() {
                return Err(HpoError::InvalidTrial {
                    reason: "intermediate score must be finite".to_string(),
                });
            }
            let should_prune = self
                .optimizer
                .tell_intermediate(trial_id, step, score)
                .map_err(|error| native_error("tell_intermediate", error))?;
            self.events.push(HpoEvent::Intermediate {
                trial_id,
                step,
                score,
                should_prune,
            });
            // libn4m terminalizes a pruned trial as part of the intermediate
            // operation. Calling tell_result(PRUNED) afterwards is invalid.
            if should_prune {
                self.events.push(HpoEvent::Terminal {
                    trial_id,
                    status: HpoTrialStatus::Pruned,
                    score: None,
                    failure: None,
                });
            }
            Ok(should_prune)
        }
        /// Terminalize natively and return the post-`tell` native snapshot.
        /// Returning the pre-tell `RUNNING` proposal would make persistence and
        /// replay lose the terminal sequence/error selected by Methods.
        pub fn tell(&mut self, trial_id: i64, terminal: HpoTerminal) -> HpoResult<HpoTrial> {
            let (status, score, failure) = match terminal {
                HpoTerminal::Completed { score } if score.is_finite() => {
                    (TrialStatus::Completed, score, None)
                }
                HpoTerminal::Completed { .. } => {
                    return Err(HpoError::InvalidTrial {
                        reason: "terminal score must be finite".to_string(),
                    })
                }
                HpoTerminal::Failed { failure } => (TrialStatus::Failed, 0.0, Some(failure)),
                // Native pruning has already terminalized at intermediate
                // reporting time and deliberately rejects a TrialError here.
                HpoTerminal::Pruned { failure } => (TrialStatus::Pruned, 0.0, Some(failure)),
                HpoTerminal::Cancelled { failure } => (TrialStatus::Cancelled, 0.0, Some(failure)),
            };
            let native_failure = matches!(status, TrialStatus::Failed | TrialStatus::Cancelled)
                .then_some(failure.as_ref())
                .flatten()
                .map(|failure| TrialError {
                    code: failure.code.clone(),
                    message: failure.message.clone(),
                    retryable: failure.retryable,
                });
            self.optimizer
                .tell_result(trial_id, status, score, native_failure.as_ref())
                .map_err(|error| native_error("tell_result", error))?;
            let snapshot = self.snapshot_for(trial_id)?;
            self.events.push(HpoEvent::Terminal {
                trial_id,
                status: snapshot.status,
                score: snapshot.score,
                failure: snapshot.failure.clone(),
            });
            Ok(snapshot)
        }
        #[allow(dead_code)]
        pub fn evaluate_one<E: HpoEvaluator>(
            &mut self,
            evaluator: &mut E,
            boundary: &mut HpoEvaluationBoundary<'_>,
        ) -> HpoResult<HpoTrial> {
            boundary.validate()?;
            let trial = self.ask()?;
            let (terminal, pruned) = {
                let mut reporter = MethodsHpoReporter {
                    study: self,
                    trial_id: trial.id,
                    pruned: None,
                };
                let terminal = evaluator.evaluate_with_reporter(&trial, boundary, &mut reporter);
                (terminal, reporter.pruned.take())
            };
            let terminal = match terminal {
                Ok(terminal) => terminal,
                Err(error) => {
                    if pruned.is_some() {
                        // The reporter's native intermediate call already
                        // terminalized the trial; never issue a second tell.
                        return Err(error);
                    }
                    let failure = HpoFailure {
                        code: "HPO_EVALUATION".to_string(),
                        message: error.to_string(),
                        retryable: true,
                    };
                    // Do not strand a native RUNNING trial when the DAG-ML
                    // evaluator itself fails. Preserve the original error.
                    let _ = self.tell(trial.id, HpoTerminal::Failed { failure });
                    return Err(error);
                }
            };
            if let Some(snapshot) = pruned {
                // Pruning is terminalized by tell_intermediate. The evaluator
                // must not turn that native decision into a later tell result.
                return Ok(snapshot);
            }
            self.tell(trial.id, terminal)
        }
        pub fn best(&self) -> HpoResult<Option<HpoBestTrial>> {
            let Some((trial, score)) = self
                .optimizer
                .best()
                .map_err(|error| native_error("best", error))?
            else {
                return Ok(None);
            };
            let id = trial
                .id()
                .map_err(|error| native_error("trial_get_id", error))?;
            self.snapshot_for(id)
                .map(|trial| Some(HpoBestTrial { trial, score }))
        }
        pub fn trials(&self) -> HpoResult<Vec<HpoTrial>> {
            self.optimizer
                .trials(0)
                .map_err(|error| native_error("trials", error))?
                .iter()
                .map(snapshot_trial)
                .collect()
        }
        pub fn save_checkpoint(&self) -> HpoResult<HpoCheckpointArtifact> {
            let payload = self
                .optimizer
                .save_n4mopt()
                .map_err(|error| native_error("save_n4mopt", error))?;
            if payload.len() > MAX_HPO_CHECKPOINT_BYTES {
                return Err(HpoError::InvalidCheckpoint {
                    reason: "native checkpoint exceeds configured limit".to_string(),
                });
            }
            methods_checkpoint(
                self.manifest.binding.clone(),
                self.backend_abi.clone(),
                payload,
            )
        }
        fn snapshot_for(&self, id: i64) -> HpoResult<HpoTrial> {
            self.optimizer
                .trials(id)
                .map_err(|error| native_error("trials", error))?
                .into_iter()
                .find(|trial| trial.id == id)
                .ok_or_else(|| HpoError::InvalidTrial {
                    reason: format!("native trial history omitted committed trial `{id}`"),
                })
                .and_then(|trial| snapshot_trial(&trial))
        }
    }

    pub(crate) fn create_space(space: &HpoSearchSpace) -> HpoResult<SearchSpace> {
        let mut result =
            SearchSpace::new().map_err(|error| native_error("search_space_create", error))?;
        for parameter in &space.parameters {
            let call = match parameter {
                HpoParameter::Int {
                    name,
                    low,
                    high,
                    step,
                    log,
                } => result.add_int(name, *low, *high, *step, *log),
                HpoParameter::Float {
                    name,
                    low,
                    high,
                    step,
                    log,
                } => result.add_float(name, *low, *high, *step, *log),
                HpoParameter::Categorical { name, values } => result
                    .add_categorical(name, &values.iter().map(map_category).collect::<Vec<_>>()),
                HpoParameter::Ordinal { name, values } => result.add_ordinal(name, values),
                HpoParameter::SortedTuple {
                    name,
                    length,
                    low,
                    high,
                    integer,
                } => result.add_sorted_tuple(name, *length, *low, *high, *integer),
            };
            call.map_err(|error| native_error("search_space_add", error))?;
        }
        Ok(result)
    }
    fn map_category(value: &HpoCategory) -> Category {
        match value {
            HpoCategory::String(value) => Category::Str(value.clone()),
            HpoCategory::Integer(value) => Category::Int(*value),
            HpoCategory::Float(value) => Category::Float(*value),
            HpoCategory::Boolean(value) => Category::Bool(*value),
        }
    }
    pub(crate) fn create_options(config: &HpoOptimizerConfig) -> OptimizerOptions {
        OptimizerOptions {
            sampler: match config.sampler {
                HpoSampler::Random => Sampler::Random,
                HpoSampler::Sobol => Sampler::Sobol,
                HpoSampler::Lhs => Sampler::Lhs,
                HpoSampler::Ternary => Sampler::Ternary,
                HpoSampler::Ga => Sampler::Ga,
                HpoSampler::Pso => Sampler::Pso,
                HpoSampler::Cmaes => Sampler::Cmaes,
                HpoSampler::Tpe => Sampler::Tpe,
                HpoSampler::GpEi => Sampler::GpEi,
            },
            pruner: match config.pruner {
                HpoPruner::None => Pruner::None,
                HpoPruner::Median => Pruner::Median,
                HpoPruner::Asha => Pruner::Asha,
                HpoPruner::Hyperband => Pruner::Hyperband,
                HpoPruner::Racing => Pruner::Racing,
            },
            direction: match config.direction {
                HpoDirection::Auto => Direction::Auto,
                HpoDirection::Minimize => Direction::Minimize,
                HpoDirection::Maximize => Direction::Maximize,
            },
            metric: match config.metric {
                HpoMetric::Rmse => n4m::Metric::Rmse,
                HpoMetric::Mse => n4m::Metric::Mse,
                HpoMetric::Mae => n4m::Metric::Mae,
                HpoMetric::R2 => n4m::Metric::R2,
                HpoMetric::Accuracy => n4m::Metric::Accuracy,
                HpoMetric::BalancedAccuracy => n4m::Metric::BalancedAccuracy,
                HpoMetric::F1 => n4m::Metric::F1,
                HpoMetric::Logloss => n4m::Metric::Logloss,
            },
            seed: config.seed,
            n_startup_trials: config.n_startup_trials,
            max_resource: config.max_resource,
            reduction_factor: config.reduction_factor,
            ..OptimizerOptions::default()
        }
    }
    fn map_status(value: TrialStatus) -> HpoTrialStatus {
        match value {
            TrialStatus::Running => HpoTrialStatus::Running,
            TrialStatus::Completed => HpoTrialStatus::Completed,
            TrialStatus::Pruned => HpoTrialStatus::Pruned,
            TrialStatus::Failed => HpoTrialStatus::Failed,
            TrialStatus::Cancelled => HpoTrialStatus::Cancelled,
        }
    }
    fn snapshot_trial(value: &TrialSnapshot) -> HpoResult<HpoTrial> {
        let mut parameters = BTreeMap::new();
        for (name, parameter) in &value.parameters {
            parameters.insert(
                name.clone(),
                HpoTrialParameter {
                    name: name.clone(),
                    value: parameter.value,
                    native_kind: Some(map_parameter_kind(parameter.kind)),
                    category_type: parameter.category_type.map(map_category_type),
                    integer: parameter.integer,
                    active: parameter.active,
                    category_index: parameter.category_index,
                    category_label: parameter.category_label.clone(),
                },
            );
        }
        Ok(HpoTrial {
            id: value.id,
            ask_sequence: value.ask_sequence,
            terminal_sequence: value.terminal_sequence,
            parameters,
            parameter_order: value.parameter_order.clone(),
            status: map_status(value.status),
            score: value.score,
            rung: value.rung,
            duration: value.duration,
            intermediates: value
                .intermediates
                .iter()
                .map(|item| HpoIntermediate {
                    sequence: item.sequence,
                    step: item.step,
                    score: item.score,
                    should_prune: item.should_prune,
                })
                .collect(),
            failure: value.error.as_ref().map(|item| HpoFailure {
                code: item.code.clone(),
                message: item.message.clone(),
                retryable: item.retryable,
            }),
        })
    }
    fn map_parameter_kind(value: n4m::ParameterKind) -> HpoNativeParameterKind {
        match value {
            n4m::ParameterKind::Int => HpoNativeParameterKind::Int,
            n4m::ParameterKind::Float => HpoNativeParameterKind::Float,
            n4m::ParameterKind::LogInt => HpoNativeParameterKind::LogInt,
            n4m::ParameterKind::LogFloat => HpoNativeParameterKind::LogFloat,
            n4m::ParameterKind::Categorical => HpoNativeParameterKind::Categorical,
            n4m::ParameterKind::Ordinal => HpoNativeParameterKind::Ordinal,
            n4m::ParameterKind::SortedTuple => HpoNativeParameterKind::SortedTuple,
        }
    }
    fn map_category_type(value: n4m::CategoryType) -> HpoCategoryType {
        match value {
            n4m::CategoryType::Str => HpoCategoryType::String,
            n4m::CategoryType::Int => HpoCategoryType::Integer,
            n4m::CategoryType::Float => HpoCategoryType::Float,
            n4m::CategoryType::Bool => HpoCategoryType::Boolean,
        }
    }
    fn native_error(operation: &str, error: Error) -> HpoError {
        HpoError::Native {
            operation: operation.to_string(),
            error: to_native_error(error),
        }
    }
    fn to_native_error(error: Error) -> HpoNativeError {
        HpoNativeError {
            status: error.status,
            kind: format!("{:?}", error.kind).to_lowercase(),
            retryable: matches!(
                error.kind,
                ErrorKind::OutOfMemory
                    | ErrorKind::BackendUnavailable
                    | ErrorKind::Cancelled
                    | ErrorKind::Io
            ),
            message: error.message,
        }
    }
}

use native::MethodsHpoStudy;
pub(crate) use native::{create_options, create_space};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::methods::{
        controllers::pls::validate_methods_pls_descriptor_against_params, MethodsRuntimeLinkage,
    };
    use crate::methods::{
        inspect_methods_native_predictor_bytes_v1, validate_methods_pls_node_params,
    };
    use dag_ml_core::controller::{
        ArtifactPolicy, ControllerCapability, ControllerFitScope, ControllerManifest,
        ControllerRegistry, RngPolicy,
    };
    use dag_ml_core::graph::{GraphInterface, GraphSpec, NodeKind, NodeSpec, PortSchema};
    use dag_ml_core::metrics::RegressionMetricKind;
    use dag_ml_core::phase::Phase;
    use dag_ml_core::plan::{build_execution_plan, CampaignSpec, ExecutionPlan};
    use std::collections::BTreeSet;

    fn n4mm_ref(controller: &str, abi_min_minor: Option<u32>) -> dag_ml_core::runtime::ArtifactRef {
        dag_ml_core::runtime::ArtifactRef {
            id: dag_ml_core::ArtifactId::new(format!("artifact:{controller}:abi-test")).unwrap(),
            kind: "n4m_model".to_string(),
            controller_id: dag_ml_core::ControllerId::new(controller).unwrap(),
            backend: Some(dag_ml_core::runtime::ArtifactBackend::Raw),
            uri: None,
            content_fingerprint: None,
            size_bytes: None,
            plugin: None,
            plugin_version: None,
            abi_major: abi_min_minor.map(|_| METHODS_ABI_MAJOR),
            abi_min_minor,
            native_predictor_descriptor: None,
            native_estimator_descriptor: None,
        }
    }

    #[test]
    fn methods_n4mm_abi_contract_is_capability_derived_and_fail_closed() {
        let historical_pls = n4mm_ref(METHODS_PLS_CONTROLLER_ID, None);
        assert_eq!(
            methods_n4mm_abi_requirement(&historical_pls).unwrap(),
            (METHODS_ABI_MAJOR, METHODS_PLS_N4MM_MIN_ABI_MINOR)
        );
        validate_methods_abi_compatibility(2, 2, 2, 0).unwrap();
        validate_methods_abi_compatibility(2, 3, 2, 0).unwrap();

        let ridge = n4mm_ref(
            METHODS_RIDGE_CONTROLLER_ID,
            Some(METHODS_IMPORTED_LINEAR_N4MM_MIN_ABI_MINOR),
        );
        let requirement = methods_n4mm_abi_requirement(&ridge).unwrap();
        assert!(validate_methods_abi_compatibility(2, 2, requirement.0, requirement.1).is_err());
        validate_methods_abi_compatibility(2, 3, requirement.0, requirement.1).unwrap();

        assert!(
            methods_n4mm_abi_requirement(&n4mm_ref(METHODS_RIDGE_CONTROLLER_ID, None))
                .unwrap_err()
                .to_string()
                .contains("requires an explicit ABI minimum")
        );
        assert!(methods_n4mm_abi_requirement(&n4mm_ref(
            METHODS_PLS_CONTROLLER_ID,
            Some(METHODS_IMPORTED_LINEAR_N4MM_MIN_ABI_MINOR),
        ))
        .is_err());

        let mut v3 = n4mm_ref(
            METHODS_PLS_CONTROLLER_ID,
            Some(METHODS_COMPONENT_RESOLUTION_N4MM_MIN_ABI_MINOR),
        );
        let mut descriptor: dag_ml_core::runtime::NativePredictorDescriptorV1 =
            serde_json::from_value(serde_json::json!({
                "descriptor_type": "dagml.native_predictor_descriptor.v1",
                "schema_version": 1,
                "artifact_sha256": "a".repeat(64),
                "owner_controller": METHODS_PLS_CONTROLLER_ID,
                "format": "N4MM", "format_version": 3,
                "writer_abi": {"major": 2, "minor": 20, "patch": 0},
                "storage_algorithm": 0, "capabilities": 3,
                "dimensions": {"training_samples": 8, "n_features": 3, "n_targets": 1, "n_components": 1},
                "descriptor_fingerprint": ""
            })).unwrap();
        descriptor.descriptor_fingerprint = descriptor.compute_fingerprint().unwrap();
        descriptor.validate().unwrap();
        v3.native_predictor_descriptor = Some(descriptor);
        assert_eq!(methods_n4mm_abi_requirement(&v3).unwrap(), (2, 20));
        assert!(validate_methods_abi_compatibility(2, 19, 2, 20).is_err());
        validate_methods_abi_compatibility(2, 20, 2, 20).unwrap();
        v3.abi_min_minor = Some(METHODS_PIPELINE_N4MM_MIN_ABI_MINOR);
        assert!(methods_n4mm_abi_requirement(&v3).is_err());
        v3.abi_major = None;
        v3.abi_min_minor = None;
        assert!(methods_n4mm_abi_requirement(&v3).is_err());
    }

    use dag_ml_core::runtime::{
        ArtifactBackend, ArtifactMaterializationRequest, ArtifactRef, RuntimeController,
        RuntimeControllerRegistry, RuntimeHpoExecutionContext, RuntimeHpoIntermediate,
        RuntimeHpoIntermediateOutcome, RuntimeHpoProvenance, RuntimeHpoSelectionTarget,
        RuntimeHpoTerminal,
    };

    fn native_runtime() -> MethodsRuntime {
        crate::native_methods_replay::configure_methods_runtime_for_source(std::path::Path::new(
            &std::env::var_os("NIRS4ALL_METHODS_LIB").unwrap(),
        ))
        .unwrap()
    }

    #[test]
    fn methods_runtime_refuses_relative_library_paths_before_native_loading() {
        assert!(matches!(
            MethodsRuntime::configure("libn4m.so"),
            Err(HpoError::RuntimeConfiguration { reason })
                if reason == "libn4m path must be absolute"
        ));
    }

    #[cfg(feature = "methods-dynamic")]
    #[test]
    fn dynamic_runtime_has_no_implicit_linked_image() {
        assert_eq!(MethodsRuntime::LINKAGE, MethodsRuntimeLinkage::Dynamic);
        assert!(matches!(
            MethodsRuntime::linked(),
            Err(HpoError::RuntimeConfiguration { reason })
                if reason.contains("dynamic Methods runtime")
        ));
    }

    #[cfg(feature = "methods-linked")]
    #[test]
    fn linked_runtime_attests_the_single_mapped_image() {
        let runtime = MethodsRuntime::linked().unwrap();
        let identity = runtime.identity().unwrap();
        assert_eq!(identity.linkage, MethodsRuntimeLinkage::Linked);
        assert_eq!(identity.library_path, runtime.library_path());
        assert!(identity
            .library_path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("libn4m.so")));
        assert_eq!(identity.library_sha256.len(), 64);
        let bytes = std::fs::read(runtime.library_path()).unwrap();
        assert_eq!(
            identity.library_sha256,
            format!("{:x}", Sha256::digest(&bytes))
        );
        assert_eq!(identity.abi_version.0, METHODS_ABI_MAJOR);
        assert!(!identity.version.is_empty());
        // A path naming the mapped file, here its canonical spelling, is the
        // same runtime; nothing is loaded.
        assert_eq!(
            MethodsRuntime::configure(runtime.library_path()).unwrap(),
            runtime
        );
        runtime.ensure_process_binding().unwrap();
    }

    #[cfg(feature = "methods-linked")]
    #[test]
    fn linked_runtime_refuses_a_byte_identical_copy_without_loading_it() {
        let runtime = MethodsRuntime::linked().unwrap();
        let directory =
            std::env::temp_dir().join(format!("dag_ml_linked_copy_{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let copy = directory.join("libn4m.so.copy");
        std::fs::copy(runtime.library_path(), &copy).unwrap();
        let refused = MethodsRuntime::configure(&copy);
        std::fs::remove_dir_all(&directory).unwrap();
        assert!(matches!(
            refused,
            Err(HpoError::RuntimeConfiguration { reason })
                if reason.contains("is not the image linked into this process")
        ));
        // Still exactly one mapped image: the copy was never opened.
        assert_eq!(MethodsRuntime::linked().unwrap(), runtime);
    }

    #[test]
    fn methods_pls_refuses_noncanonical_historical_sklearn_defaults() {
        let mut params: BTreeMap<String, serde_json::Value> = serde_json::from_str(include_str!(
            "../../../tests/fixtures/methods/package/studio_pls_regression_v1_params.json"
        ))
        .unwrap();
        params.insert("scale".to_string(), serde_json::json!(false));

        assert!(validate_methods_pls_node_params(&params)
            .unwrap_err()
            .to_string()
            .contains("historical sklearn parameters must keep canonical defaults"));
    }

    #[test]
    fn methods_runtime_registers_all_controllers_atomically() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let runtime = native_runtime();
        let hpo_id = dag_ml_core::ControllerId::new("controller:tuner.methods").unwrap();
        let mut registry = RuntimeControllerRegistry::new();

        register_methods_runtime_controllers(&mut registry, hpo_id.clone(), runtime.clone())
            .unwrap();
        let pls_id = dag_ml_core::ControllerId::new(METHODS_PLS_CONTROLLER_ID).unwrap();
        let ridge_id = dag_ml_core::ControllerId::new(METHODS_RIDGE_CONTROLLER_ID).unwrap();
        assert!(registry.get(&pls_id).is_some());
        assert!(registry.get(&ridge_id).is_some());
        assert!(registry.get(&hpo_id).is_some());

        let error = register_methods_runtime_controllers(&mut registry, hpo_id.clone(), runtime)
            .unwrap_err();
        assert!(error.to_string().contains("duplicate runtime controller"));
        assert!(registry.get(&pls_id).is_some());
        assert!(registry.get(&ridge_id).is_some());
        assert!(registry.get(&hpo_id).is_some());
    }

    #[test]
    fn methods_pls_hydrated_payload_release_is_idempotent_and_handle_local() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let runtime = native_runtime();
        let context = n4m::Context::new().unwrap();
        let mut config = n4m::Config::new().unwrap();
        config.set_n_components(1).unwrap();
        let x_values = [1.0, 1.0, 2.0, 4.0, 3.0, 9.0, 4.0, 16.0];
        let y_values = [1.0, 2.0, 3.0, 4.0];
        let x = n4m::MatrixRef::row_major(&x_values, 4, 2).unwrap();
        let y = n4m::MatrixRef::row_major(&y_values, 4, 1).unwrap();
        let payload = n4m::Model::fit(&context, &config, x, y)
            .unwrap()
            .export_n4mm()
            .unwrap();
        let payload = dag_ml_core::StateBytes::from(payload);
        let controller = MethodsPlsController::new(runtime);
        let controller_id = controller.controller_id().clone();
        let descriptor =
            inspect_methods_native_predictor_bytes_v1(&controller_id, &payload).unwrap();
        let required_minor = if descriptor.format_version == 3 {
            METHODS_COMPONENT_RESOLUTION_N4MM_MIN_ABI_MINOR
        } else {
            METHODS_PLS_N4MM_MIN_ABI_MINOR
        };
        let request = ArtifactMaterializationRequest {
            run_id: dag_ml_core::RunId::new("run:methods-pls.release").unwrap(),
            bundle_id: dag_ml_core::BundleId::new("bundle:methods-pls.release").unwrap(),
            node_id: dag_ml_core::NodeId::new("model:methods-pls").unwrap(),
            phase: Phase::Predict,
            variant_id: None,
            controller_id: controller_id.clone(),
            artifact: ArtifactRef {
                id: dag_ml_core::ArtifactId::new("artifact:methods-pls.release").unwrap(),
                kind: "n4m_model".to_string(),
                controller_id: controller_id.clone(),
                backend: Some(ArtifactBackend::Raw),
                uri: Some("methods/release.n4mm".to_string()),
                content_fingerprint: Some(format!("{:x}", Sha256::digest(&payload))),
                size_bytes: Some(payload.len() as u64),
                plugin: None,
                plugin_version: None,
                abi_major: Some(METHODS_ABI_MAJOR),
                abi_min_minor: Some(required_minor),
                native_predictor_descriptor: Some(descriptor),
                native_estimator_descriptor: None,
            },
            params_fingerprint: "params:methods-pls.release".to_string(),
            training_loss_fingerprint: None,
        };

        let first = controller
            .hydrate_artifact_payload(&request, &payload)
            .unwrap();
        assert_eq!(controller.hydrated_payload_count().unwrap(), 1);
        controller
            .release_hydrated_artifact_payload(&first)
            .unwrap();
        controller
            .release_hydrated_artifact_payload(&first)
            .unwrap();
        assert_eq!(controller.hydrated_payload_count().unwrap(), 0);

        let second = controller
            .hydrate_artifact_payload(&request, &payload)
            .unwrap();
        assert_ne!(first.handle, second.handle);
        controller
            .release_hydrated_artifact_payload(&second)
            .unwrap();
        assert_eq!(controller.hydrated_payload_count().unwrap(), 0);
    }

    #[test]
    fn native_predictor_descriptor_binds_pls_and_affine_bytes_fail_closed() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let runtime = native_runtime();
        let context = n4m::Context::new().unwrap();
        let mut config = n4m::Config::new().unwrap();
        config.set_n_components(1).unwrap();
        let x_values = [1.0, 1.0, 2.0, 4.0, 3.0, 9.0, 4.0, 16.0];
        let y_values = [1.0, 2.0, 3.0, 4.0];
        let x = n4m::MatrixRef::row_major(&x_values, 4, 2).unwrap();
        let y = n4m::MatrixRef::row_major(&y_values, 4, 1).unwrap();
        let pls_payload = n4m::Model::fit(&context, &config, x, y)
            .unwrap()
            .export_n4mm()
            .unwrap();
        let pls_id = dag_ml_core::ControllerId::new(METHODS_PLS_CONTROLLER_ID).unwrap();
        let pls_descriptor =
            inspect_methods_native_predictor_bytes_v1(&pls_id, &pls_payload).unwrap();
        assert_eq!(pls_descriptor.storage_algorithm, 0);
        assert_eq!(
            pls_descriptor.dimensions,
            dag_ml_core::runtime::NativePredictorDimensionsV1 {
                training_samples: 4,
                n_features: 2,
                n_targets: 1,
                n_components: 1,
            }
        );
        assert_ne!(
            pls_descriptor.capabilities & n4m::SERIALIZED_MODEL_CAPABILITY_PREDICT,
            0
        );

        let mut pipeline_config = n4m::Config::new().unwrap();
        pipeline_config.set_n_components(1).unwrap();
        pipeline_config.set_snv_savgol_pipeline(3, 2).unwrap();
        let pipeline_x_values = [
            1.0, 1.5, 2.0, 2.5, 2.0, 3.0, 4.0, 5.0, 3.0, 5.0, 8.0, 13.0, 4.0, 7.0, 11.0, 16.0,
        ];
        let pipeline_x = n4m::MatrixRef::row_major(&pipeline_x_values, 4, 4).unwrap();
        let pipeline_payload = n4m::Model::fit(&context, &pipeline_config, pipeline_x, y)
            .unwrap()
            .export_n4mm()
            .unwrap();
        let native_pipeline = n4m::inspect_n4mm(&pipeline_payload)
            .unwrap()
            .pipeline
            .unwrap();
        assert_eq!(
            native_pipeline.semantic_profile,
            n4m::PipelineSemanticProfile::Nirs4allSnvSavgolV1
        );
        assert_eq!(native_pipeline.snv_ddof, 0);
        assert_eq!(
            native_pipeline.savgol_mode,
            n4m::SerializedSavitzkyGolayMode::Interp
        );
        let pipeline_descriptor =
            inspect_methods_native_predictor_bytes_v1(&pls_id, &pipeline_payload).unwrap();
        assert_eq!(
            pipeline_descriptor.format_version,
            if runtime.abi_version().1 >= METHODS_COMPONENT_RESOLUTION_N4MM_MIN_ABI_MINOR {
                3
            } else {
                2
            }
        );
        let inspected_pipeline = pipeline_descriptor.pipeline.as_ref().unwrap();
        assert_eq!(inspected_pipeline.savgol_window, 3);
        assert_eq!(inspected_pipeline.savgol_poly_degree, 2);
        assert_eq!(
            inspected_pipeline.native_fingerprint,
            format!("{:016x}", native_pipeline.fingerprint)
        );
        let params = BTreeMap::from([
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
        validate_methods_pls_descriptor_against_params(&params, Some(&pipeline_descriptor))
            .unwrap();
        let mut spoofed = params;
        spoofed.get_mut("pipeline").unwrap()["savgol_window"] = serde_json::json!(5);
        assert!(validate_methods_pls_descriptor_against_params(
            &spoofed,
            Some(&pipeline_descriptor)
        )
        .unwrap_err()
        .to_string()
        .contains("do not match"));

        let coefficients = [2.0, 0.5, -1.0, 3.0];
        let intercept = [1.5, -2.0];
        let affine_payload =
            n4m::Model::import_linear_predictor(&context, 17, 2, 2, &coefficients, &intercept)
                .unwrap()
                .export_n4mm()
                .unwrap();
        let ridge_id = dag_ml_core::ControllerId::new(METHODS_RIDGE_CONTROLLER_ID).unwrap();
        let ridge_descriptor =
            inspect_methods_native_predictor_bytes_v1(&ridge_id, &affine_payload).unwrap();
        assert_eq!(ridge_descriptor.storage_algorithm, 11);
        assert_eq!(ridge_descriptor.dimensions.n_components, 0);
        assert_eq!(
            ridge_descriptor.capabilities
                & (n4m::SERIALIZED_MODEL_CAPABILITY_PREDICT
                    | n4m::SERIALIZED_MODEL_CAPABILITY_AFFINE),
            n4m::SERIALIZED_MODEL_CAPABILITY_PREDICT | n4m::SERIALIZED_MODEL_CAPABILITY_AFFINE
        );

        assert!(
            inspect_methods_native_predictor_bytes_v1(&ridge_id, &pls_payload)
                .unwrap_err()
                .to_string()
                .contains("not product-supported")
        );
        assert!(
            inspect_methods_native_predictor_bytes_v1(&pls_id, &affine_payload)
                .unwrap_err()
                .to_string()
                .contains("not product-supported")
        );
        let mut tampered = pls_payload.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 1;
        assert!(inspect_methods_native_predictor_bytes_v1(&pls_id, &tampered).is_err());

        let request_for =
            |controller_id: dag_ml_core::ControllerId,
             payload: &[u8],
             descriptor: dag_ml_core::runtime::NativePredictorDescriptorV1,
             abi_min_minor: u32| ArtifactMaterializationRequest {
                run_id: dag_ml_core::RunId::new("run:descriptor-test").unwrap(),
                bundle_id: dag_ml_core::BundleId::new("bundle:descriptor-test").unwrap(),
                node_id: dag_ml_core::NodeId::new("model:descriptor-test").unwrap(),
                phase: Phase::Predict,
                variant_id: None,
                controller_id: controller_id.clone(),
                artifact: ArtifactRef {
                    id: dag_ml_core::ArtifactId::new("artifact:descriptor-test").unwrap(),
                    kind: "n4m_model".to_string(),
                    controller_id,
                    backend: Some(ArtifactBackend::Raw),
                    uri: Some("methods/descriptor-test.n4mm".to_string()),
                    content_fingerprint: Some(format!("{:x}", Sha256::digest(payload))),
                    size_bytes: Some(payload.len() as u64),
                    plugin: None,
                    plugin_version: None,
                    abi_major: Some(METHODS_ABI_MAJOR),
                    abi_min_minor: Some(abi_min_minor),
                    native_predictor_descriptor: Some(descriptor),
                    native_estimator_descriptor: None,
                },
                params_fingerprint: "a".repeat(64),
                training_loss_fingerprint: None,
            };

        let pls_controller = MethodsPlsController::new(runtime.clone());
        let pls_min_minor = if pls_descriptor.format_version == 3 {
            METHODS_COMPONENT_RESOLUTION_N4MM_MIN_ABI_MINOR
        } else {
            METHODS_PLS_N4MM_MIN_ABI_MINOR
        };
        let good_pls = request_for(
            pls_id.clone(),
            &pls_payload,
            pls_descriptor.clone(),
            pls_min_minor,
        );
        let handle = pls_controller
            .hydrate_artifact_payload(&good_pls, &pls_payload.clone().into())
            .unwrap();
        pls_controller
            .release_hydrated_artifact_payload(&handle)
            .unwrap();

        let mut wrong_dimensions = pls_descriptor.clone();
        wrong_dimensions.dimensions.n_features += 1;
        wrong_dimensions.descriptor_fingerprint = wrong_dimensions.compute_fingerprint().unwrap();
        let wrong_dimensions_request =
            request_for(pls_id, &pls_payload, wrong_dimensions, pls_min_minor);
        assert!(pls_controller
            .hydrate_artifact_payload(&wrong_dimensions_request, &pls_payload.clone().into())
            .unwrap_err()
            .to_string()
            .contains("does not match its inspected predictor descriptor"));

        let ridge_controller = MethodsRidgeController::new(runtime);
        let good_ridge = request_for(
            ridge_id,
            &affine_payload,
            ridge_descriptor,
            METHODS_IMPORTED_LINEAR_N4MM_MIN_ABI_MINOR,
        );
        let ridge_handle = ridge_controller
            .hydrate_artifact_payload(&good_ridge, &affine_payload.clone().into())
            .unwrap();
        ridge_controller
            .release_hydrated_artifact_payload(&ridge_handle)
            .unwrap();

        let mut future = pls_descriptor;
        future.schema_version = 2;
        future.descriptor_fingerprint = future.compute_fingerprint().unwrap();
        assert!(future
            .validate()
            .unwrap_err()
            .to_string()
            .contains("unsupported native predictor descriptor"));
    }

    fn ledger_trial(score: f64) -> HpoTrial {
        HpoTrial {
            id: 7,
            ask_sequence: 3,
            terminal_sequence: Some(4),
            parameters: BTreeMap::new(),
            parameter_order: Vec::new(),
            status: HpoTrialStatus::Completed,
            score: Some(score),
            rung: 0,
            duration: 0.25,
            intermediates: vec![HpoIntermediate {
                sequence: 2,
                step: 0,
                score,
                should_prune: false,
            }],
            failure: None,
        }
    }

    #[test]
    fn restored_ledger_accepts_only_one_ulp_score_drift_after_tcv1_projection() {
        let native = canonical_hpo_terminal_ledger(vec![ledger_trial(1.0)]).unwrap();
        let mut one_ulp = native.clone();
        one_ulp[0].score = Some(f64::from_bits(1.0_f64.to_bits() + 1));
        one_ulp[0].intermediates[0].score = f64::from_bits(1.0_f64.to_bits() + 1);
        let one_ulp = canonical_hpo_terminal_ledger(one_ulp).unwrap();
        assert!(hpo_terminal_trials_match(&native, &one_ulp));

        let mut two_ulps = native.clone();
        two_ulps[0].score = Some(f64::from_bits(1.0_f64.to_bits() + 2));
        assert!(!hpo_terminal_trials_match(&native, &two_ulps));

        let mut tampered = native.clone();
        tampered[0].score = Some(99.0);
        assert!(!hpo_terminal_trials_match(&native, &tampered));
    }

    #[test]
    fn historical_n4mopt_defaults_to_first_implemented_abi_and_new_writer_emits_it() {
        let payload = vec![1_u8, 2, 3];
        let historical = serde_json::json!({
            "schema_version": HPO_CHECKPOINT_SCHEMA_VERSION,
            "artifact_kind": N4MOPT_ARTIFACT_KIND,
            "format": N4MOPT_FORMAT,
            "binding": {
                "controller_id": "controller:hpo",
                "study_id": "study:one",
                "search_space_fingerprint": "a",
                "optimizer_fingerprint": "b"
            },
            "backend_abi": "n4m-abi-2.2",
            "opaque_payload": payload,
            "payload_sha256": payload_sha256(&[1, 2, 3])
        });
        let checkpoint: HpoCheckpointArtifact = serde_json::from_value(historical).unwrap();
        assert_eq!(checkpoint.abi_major, METHODS_ABI_MAJOR);
        assert_eq!(checkpoint.abi_min_minor, METHODS_N4MOPT_MIN_ABI_MINOR);
        checkpoint.validate().unwrap();
        validate_methods_checkpoint(&checkpoint).unwrap();
        for field in ["artifact_kind", "format", "abi_major", "abi_min_minor"] {
            let mut foreign = serde_json::to_value(&checkpoint).unwrap();
            foreign[field] = if field.starts_with("abi_") {
                serde_json::json!(99)
            } else {
                serde_json::json!("other")
            };
            let foreign: HpoCheckpointArtifact = serde_json::from_value(foreign).unwrap();
            foreign.validate().unwrap();
            assert!(validate_methods_checkpoint(&foreign).is_err());
        }

        let emitted = serde_json::to_value(checkpoint).unwrap();
        assert_eq!(emitted["abi_major"], METHODS_ABI_MAJOR);
        assert_eq!(emitted["abi_min_minor"], METHODS_N4MOPT_MIN_ABI_MINOR);
    }

    fn native_config() -> HpoStudyConfig {
        HpoStudyConfig {
            controller_id: "controller:methods-hpo".into(),
            study_id: "study:native-lifecycle".into(),
            backend_abi: "n4m-abi-2.2".into(),
            search_space: HpoSearchSpace {
                parameters: vec![HpoParameter::Int {
                    name: "n_components".into(),
                    low: 1,
                    high: 3,
                    step: 1,
                    log: false,
                }],
            },
            optimizer: HpoOptimizerConfig {
                sampler: HpoSampler::Random,
                pruner: HpoPruner::None,
                direction: HpoDirection::Minimize,
                metric: HpoMetric::Rmse,
                seed: 7,
                n_startup_trials: 1,
                max_resource: 0,
                reduction_factor: 0,
            },
        }
    }

    fn native_hpo_manifest(id: &str, kind: NodeKind) -> ControllerManifest {
        ControllerManifest {
            controller_id: dag_ml_core::ControllerId::new(id).unwrap(),
            controller_version: "native-hpo-test".to_string(),
            operator_kind: kind,
            priority: 0,
            supported_phases: BTreeSet::from([Phase::FitCv]),
            input_ports: Vec::new(),
            output_ports: Vec::new(),
            data_requirements: None,
            capabilities: BTreeSet::from([ControllerCapability::Deterministic]),
            operator_selectors: Vec::new(),
            terminal_procedures: Default::default(),
            terminal_procedure_roles: Default::default(),
            fit_scope: ControllerFitScope::FoldTrain,
            rng_policy: RngPolicy::UsesCoreSeed,
            artifact_policy: ArtifactPolicy::Serializable,
        }
    }

    fn native_hpo_node(id: &str, kind: NodeKind) -> NodeSpec {
        NodeSpec {
            id: dag_ml_core::NodeId::new(id).unwrap(),
            kind,
            operator: None,
            params: BTreeMap::new(),
            ports: PortSchema {
                inputs: Vec::new(),
                outputs: Vec::new(),
            },
            metadata: BTreeMap::new(),
            seed_label: None,
        }
    }

    fn attested_native_hpo_context(
        target_controller: &str,
    ) -> (
        ExecutionPlan,
        RuntimeHpoExecutionContext,
        dag_ml_core::runtime::RuntimeHpoCampaignTask,
    ) {
        let target_node_id = dag_ml_core::NodeId::new("model:methods-pls").unwrap();
        let controller_id = dag_ml_core::ControllerId::new("controller:methods-hpo").unwrap();
        let mut registry = ControllerRegistry::new();
        registry
            .register(native_hpo_manifest(target_controller, NodeKind::Model))
            .unwrap();
        let plan = build_execution_plan(
            "plan:methods-hpo-checkpoint",
            GraphSpec {
                id: "graph:methods-hpo-checkpoint".to_string(),
                interface: GraphInterface::default(),
                nodes: vec![native_hpo_node("model:methods-pls", NodeKind::Model)],
                edges: Vec::new(),
                search_space_fingerprint: None,
                metadata: BTreeMap::new(),
            },
            CampaignSpec {
                inner_cv: None,
                id: "campaign:methods-hpo-checkpoint".to_string(),
                root_seed: Some(17),
                leakage_policy: Default::default(),
                aggregation_policy: Default::default(),
                split_invocation: None,
                generation: Default::default(),
                shape_plans: BTreeMap::new(),
                data_bindings: BTreeMap::new(),
                branch_view_plans: Vec::new(),
                metadata: BTreeMap::new(),
            },
            &registry,
        )
        .unwrap();
        let context = RuntimeHpoExecutionContext {
            proposal_namespace: None,
            portable_profile: None,
            operation_id: "hpo:methods".to_string(),
            controller_id: controller_id.clone(),
            target_node_id: target_node_id.clone(),
            base_variant: plan.variants[0].clone(),
            trial_budget_total: 2,
            study: native_config(),
            parameter_paths: BTreeMap::from([(
                "n_components".to_string(),
                "n_components".to_string(),
            )]),
            resume_checkpoint: None,
            resume_variants: BTreeMap::new(),
            resume_terminal_trials: Vec::new(),
            selection: RuntimeHpoSelectionTarget {
                producer_node: target_node_id.clone(),
                producer_port: "prediction".to_string(),
                metric: RegressionMetricKind::Rmse,
                direction: HpoDirection::Minimize,
            },
            provenance: RuntimeHpoProvenance {
                graph_fingerprint: plan.graph_fingerprint.clone(),
                campaign_fingerprint: plan.campaign_fingerprint.clone(),
                controller_fingerprint: plan.controller_fingerprint.clone(),
                data_identities_fingerprint: "data-identities:methods-hpo".to_string(),
                fold_set_fingerprint: None,
                training_influence_fingerprint: "influence:methods-hpo".to_string(),
                relation_fingerprint: "relations:methods-hpo".to_string(),
            },
        };
        context.validate_for_plan(&plan).unwrap();
        let task = dag_ml_core::runtime::RuntimeHpoCampaignTask {
            run_id: dag_ml_core::RunId::new("run:methods-hpo-checkpoint").unwrap(),
            operation_id: "hpo:methods".to_string(),
            controller_id: controller_id.clone(),
            target_controller_id: plan.node_plans[&target_node_id].controller_id.clone(),
            target_node_id,
            seed: Some(17),
        };
        assert_eq!(task.controller_id, controller_id);
        (plan, context, task)
    }

    fn proposal_components(proposal: &dag_ml_core::runtime::RuntimeHpoProposal) -> i64 {
        let choice = proposal.variant.choices.get("native_hpo").unwrap();
        let override_ = choice.param_overrides.first().unwrap();
        assert_eq!(override_.params.len(), 1);
        override_.params["n_components"].as_i64().unwrap()
    }

    fn assert_runtime_refusal(error: dag_ml_core::DagMlError) {
        assert!(matches!(
            error,
            dag_ml_core::DagMlError::RuntimeValidation(_)
        ));
    }

    #[test]
    fn role_profile_native_boolean_projection_survives_checkpoint_restore() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        // Exercise the real optimizer codec, independently of model fitting.
        // Full plan/preflight/REFIT qualification lives in the public SDK campaign.
        let (_, mut context, task) =
            attested_native_hpo_context(crate::methods::METHODS_NATIVE_REGRESSION_CONTROLLER);
        context.portable_profile = Some(crate::methods::METHODS_PLS_ROLE_PROFILE.into());
        context
            .study
            .search_space
            .parameters
            .push(HpoParameter::Categorical {
                name: "scale".into(),
                values: vec![HpoCategory::Boolean(false), HpoCategory::Boolean(true)],
            });
        context
            .parameter_paths
            .insert("scale".into(), "scale".into());
        let controller = MethodsHpoController::new(task.controller_id.clone(), native_runtime());
        let (_, _, wrong_target) = attested_native_hpo_context("controller:methods-pls");
        assert!(matches!(
            controller.create_tuner_session(&wrong_target, &context),
            Err(dag_ml_core::DagMlError::RuntimeValidation(message))
                if message == "runtime HPO portable profile/target controller mismatch"
        ));
        let mut session = controller.create_tuner_session(&task, &context).unwrap();
        let first = session.ask().unwrap().unwrap();
        let projected = &first.variant.choices["native_hpo"].param_overrides[0].params;
        assert_eq!(projected.len(), 2);
        assert!((1..=3).contains(&projected["n_components"].as_i64().unwrap()));
        assert!(projected["scale"].is_boolean());
        session
            .tell(first.trial_id, RuntimeHpoTerminal::Completed { score: 1.0 })
            .unwrap();
        let checkpoint = session.checkpoint().unwrap();
        let mut native = MethodsHpoStudy::restore(context.study.clone(), &checkpoint).unwrap();
        let ledger = native.trials().unwrap();
        assert_eq!(ledger.len(), 1);
        let native_first = &ledger[0].parameters["scale"];
        assert_eq!(native_first.category_type, Some(HpoCategoryType::Boolean));
        assert_eq!(
            projected["scale"].as_bool(),
            Some(native_first.category_index == Some(1))
        );
        let expected = native.ask().unwrap();
        context.resume_checkpoint = Some(checkpoint);
        context.resume_terminal_trials = vec![dag_ml_core::runtime::RuntimeHpoTerminalSnapshot {
            trial: ledger[0].clone(),
            variant_id: Some(first.variant.variant_id.clone()),
        }];
        let mut restored = controller.create_tuner_session(&task, &context).unwrap();
        let next = restored.ask().unwrap().unwrap();
        let actual = &next.variant.choices["native_hpo"].param_overrides[0].params;
        assert_eq!(next.trial_id, expected.id);
        assert_eq!(
            actual["n_components"].as_i64(),
            Some(expected.parameters["n_components"].value as i64)
        );
        assert_eq!(
            actual["scale"].as_bool(),
            Some(expected.parameters["scale"].category_index == Some(1))
        );
        assert_ne!(first.variant.fingerprint, next.variant.fingerprint);
        let mut invalid = context.clone();
        invalid.study.search_space.parameters[1] = HpoParameter::Categorical {
            name: "scale".into(),
            values: vec![HpoCategory::Integer(0), HpoCategory::Integer(1)],
        };
        assert!(controller.create_tuner_session(&task, &invalid).is_err());
    }

    #[test]
    fn registered_methods_session_checkpoints_restores_and_refuses_tampering() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let runtime = native_runtime();
        let (plan, context, task) = attested_native_hpo_context("controller:methods-pls");
        let controller_id = task.controller_id.clone();
        let mut controllers = RuntimeControllerRegistry::new();
        controllers
            .register(Box::new(MethodsHpoController::new(
                controller_id.clone(),
                runtime,
            )))
            .unwrap();
        let controller = controllers.get(&controller_id).unwrap();

        let mut session = controller.create_tuner_session(&task, &context).unwrap();
        let first = session.ask().unwrap().unwrap();
        assert!((1..=3).contains(&proposal_components(&first)));
        assert_eq!(
            session
                .report_intermediate(RuntimeHpoIntermediate {
                    trial_id: first.trial_id,
                    step: 0,
                    score: 1.5,
                })
                .unwrap(),
            RuntimeHpoIntermediateOutcome::Continue
        );
        session
            .tell(first.trial_id, RuntimeHpoTerminal::Completed { score: 1.0 })
            .unwrap();
        let checkpoint = session.checkpoint().unwrap();
        checkpoint.validate().unwrap();
        assert_eq!(checkpoint.binding.controller_id, controller_id.as_str());
        assert_eq!(checkpoint.binding.study_id, context.study.study_id);
        assert_eq!(checkpoint.backend_abi, context.study.backend_abi);

        // Inspect the native N4MOPT trace rather than a synthetic session
        // record: the checkpoint is the only state crossing this boundary.
        let checkpoint_trace = MethodsHpoStudy::restore(context.study.clone(), &checkpoint)
            .unwrap()
            .trials()
            .unwrap();
        assert_eq!(checkpoint_trace.len(), 1);
        assert_eq!(checkpoint_trace[0].id, first.trial_id);
        assert_eq!(checkpoint_trace[0].status, HpoTrialStatus::Completed);
        assert_eq!(checkpoint_trace[0].score, Some(1.0));
        assert_eq!(
            MethodsHpoStudy::restore(context.study.clone(), &checkpoint)
                .unwrap()
                .best()
                .unwrap()
                .unwrap()
                .trial
                .id,
            first.trial_id
        );

        let mut expected = MethodsHpoStudy::restore(context.study.clone(), &checkpoint).unwrap();
        assert_eq!(expected.trials().unwrap(), checkpoint_trace);
        assert_eq!(expected.best().unwrap().unwrap().trial.id, first.trial_id);
        let expected_next = expected.ask().unwrap();
        let mut resumed_context = context.clone();
        resumed_context.resume_checkpoint = Some(checkpoint.clone());
        resumed_context.resume_terminal_trials =
            vec![dag_ml_core::runtime::RuntimeHpoTerminalSnapshot {
                trial: checkpoint_trace[0].clone(),
                variant_id: Some(first.variant.variant_id.clone()),
            }];
        resumed_context.validate_for_plan(&plan).unwrap();

        // The persisted terminal ledger is an independent, typed attestation
        // of the opaque native payload.  A modified ledger must be rejected
        // by the controller-owned restore factory, before it can expose an
        // `ask` handle to the scheduler.
        let mut tampered_ledger = resumed_context.clone();
        tampered_ledger.resume_terminal_trials[0].trial.score = Some(99.0);
        let error = match controller.create_tuner_session(&task, &tampered_ledger) {
            Err(error) => error,
            Ok(_) => panic!("tampered restored terminal ledger unexpectedly created a session"),
        };
        assert_runtime_refusal(error);

        let mut resumed = controller
            .create_tuner_session(&task, &resumed_context)
            .unwrap();
        let resumed_next = resumed.ask().unwrap().unwrap();
        assert_eq!(resumed_next.trial_id, expected_next.id);
        assert_eq!(
            proposal_components(&resumed_next),
            expected_next.parameters["n_components"].value as i64
        );
        resumed
            .report_intermediate(RuntimeHpoIntermediate {
                trial_id: resumed_next.trial_id,
                step: 0,
                score: 0.5,
            })
            .unwrap();
        resumed
            .tell(
                resumed_next.trial_id,
                RuntimeHpoTerminal::Completed { score: 0.25 },
            )
            .unwrap();
        let resumed_checkpoint = resumed.checkpoint().unwrap();
        let resumed_trace = MethodsHpoStudy::restore(context.study.clone(), &resumed_checkpoint)
            .unwrap()
            .trials()
            .unwrap();
        assert_eq!(resumed_trace.len(), 2);
        assert_eq!(resumed_trace[1].id, resumed_next.trial_id);
        assert_eq!(resumed_trace[1].status, HpoTrialStatus::Completed);
        assert_eq!(resumed_trace[1].score, Some(0.25));
        assert_eq!(
            MethodsHpoStudy::restore(context.study.clone(), &resumed_checkpoint)
                .unwrap()
                .best()
                .unwrap()
                .unwrap()
                .trial
                .id,
            resumed_next.trial_id
        );

        let mut wrong_abi = resumed_context.clone();
        wrong_abi.study.backend_abi = "n4m-abi-wrong".to_string();
        wrong_abi.validate_for_plan(&plan).unwrap();
        let error = match controller.create_tuner_session(&task, &wrong_abi) {
            Err(error) => error,
            Ok(_) => panic!("mismatched Methods ABI unexpectedly restored a session"),
        };
        assert_runtime_refusal(error);

        let mut wrong_binding = resumed_context.clone();
        wrong_binding
            .resume_checkpoint
            .as_mut()
            .unwrap()
            .binding
            .study_id = "study:wrong-binding".to_string();
        wrong_binding.validate_for_plan(&plan).unwrap();
        let error = match controller.create_tuner_session(&task, &wrong_binding) {
            Err(error) => error,
            Ok(_) => panic!("mismatched checkpoint binding unexpectedly restored a session"),
        };
        assert_runtime_refusal(error);

        let mut wrong_checksum = resumed_context;
        wrong_checksum
            .resume_checkpoint
            .as_mut()
            .unwrap()
            .opaque_payload[0] ^= 1;
        assert_runtime_refusal(wrong_checksum.validate_for_plan(&plan).unwrap_err());
        let error = match controller.create_tuner_session(&task, &wrong_checksum) {
            Err(error) => error,
            Ok(_) => panic!("bad checkpoint checksum unexpectedly restored a session"),
        };
        assert_runtime_refusal(error);
    }

    #[test]
    fn real_n4m_lifecycle_batch_trials_best_and_checkpoint() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let _runtime = native_runtime();
        let config = native_config();
        let mut study = MethodsHpoStudy::create(config.clone()).unwrap();
        let batch = study.ask_batch(2).unwrap();
        assert_eq!(batch.trials.len(), 2);
        assert!(batch.native_error.is_none());
        assert!(batch.trials.iter().all(|trial| trial.id >= 0));
        assert_eq!(batch.trials[0].parameter_order, vec!["n_components"]);

        study
            .report_intermediate(batch.trials[0].id, 0, 2.0)
            .unwrap();
        study
            .tell(batch.trials[0].id, HpoTerminal::Completed { score: 1.0 })
            .unwrap();
        study
            .tell(
                batch.trials[1].id,
                HpoTerminal::Failed {
                    failure: HpoFailure {
                        code: "EVALUATION_FAILED".into(),
                        message: "controlled test failure".into(),
                        retryable: true,
                    },
                },
            )
            .unwrap();

        let trials = study.trials().unwrap();
        assert_eq!(trials.len(), 2);
        assert_eq!(trials[0].status, HpoTrialStatus::Completed);
        assert_eq!(trials[0].score, Some(1.0));
        assert_eq!(trials[1].status, HpoTrialStatus::Failed);
        assert!(trials[1].failure.as_ref().unwrap().retryable);
        assert_eq!(study.best().unwrap().unwrap().score, 1.0);
        assert!(study
            .events()
            .iter()
            .any(|event| matches!(event, HpoEvent::Intermediate { step: 0, .. })));

        let checkpoint = study.save_checkpoint().unwrap();
        let restored = MethodsHpoStudy::restore(config, &checkpoint).unwrap();
        assert_eq!(restored.trials().unwrap().len(), 2);
    }

    #[test]
    fn real_tpe_pruner_failure_trace_and_checkpoint_resume_are_native() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let _runtime = native_runtime();
        let mut config = native_config();
        config.optimizer.sampler = HpoSampler::Tpe;
        config.optimizer.pruner = HpoPruner::Median;
        config.optimizer.n_startup_trials = 2;
        config.optimizer.seed = 51;
        let mut study = MethodsHpoStudy::create(config.clone()).unwrap();

        // Exercise a native terminal failure before any candidate scores.  The
        // trace must preserve the structured native failure rather than turn
        // it into a coordinator-side synthetic score.
        let failed = study.ask().unwrap();
        let failed = study
            .tell(
                failed.id,
                HpoTerminal::Failed {
                    failure: HpoFailure {
                        code: "CV_PROVIDER_FAILURE".into(),
                        message: "controlled fold materialization failure".into(),
                        retryable: false,
                    },
                },
            )
            .unwrap();
        assert_eq!(failed.status, HpoTrialStatus::Failed);
        assert_eq!(failed.failure.unwrap().code, "CV_PROVIDER_FAILURE");

        // These three scores model the OOF-CV intermediate produced after
        // each scheduler evaluation. `tell_intermediate` is the only route
        // used for pruning: libn4m terminalizes the bad third candidate as
        // PRUNED, and DAG-ML must not issue a second terminal tell.
        let first = study.ask().unwrap();
        assert!(!study.report_intermediate(first.id, 0, 1.0).unwrap());
        let second = study.ask().unwrap();
        assert!(!study.report_intermediate(second.id, 0, 2.0).unwrap());
        let third = study.ask().unwrap();
        assert!(study.report_intermediate(third.id, 0, 9.0).unwrap());

        let trials = study.trials().unwrap();
        let pruned = trials.iter().find(|trial| trial.id == third.id).unwrap();
        assert_eq!(pruned.status, HpoTrialStatus::Pruned);
        assert!(pruned.terminal_sequence.is_some());
        assert!(pruned
            .intermediates
            .iter()
            .any(|item| item.step == 0 && item.score == 9.0 && item.should_prune));
        assert!(study.events().iter().any(|event| {
            matches!(event, HpoEvent::Terminal { trial_id, status: HpoTrialStatus::Failed, .. } if *trial_id == failed.id)
        }));
        assert!(study.events().iter().any(|event| {
            matches!(event, HpoEvent::Terminal { trial_id, status: HpoTrialStatus::Pruned, .. } if *trial_id == third.id)
        }));

        let checkpoint = study.save_checkpoint().unwrap();
        // The bundle stores the opaque N4MOPT member through serde JSON, so
        // make the resume assertion cross that durable public boundary rather
        // than restoring from the same in-memory envelope.
        let checkpoint: HpoCheckpointArtifact =
            serde_json::from_str(&serde_json::to_string(&checkpoint).unwrap()).unwrap();
        let mut resumed = MethodsHpoStudy::restore(config, &checkpoint).unwrap();
        for _ in 0..4 {
            let uninterrupted = study.ask().unwrap();
            let restored = resumed.ask().unwrap();
            assert_eq!(uninterrupted.id, restored.id);
            assert_eq!(uninterrupted.parameter_order, restored.parameter_order);
            assert_eq!(uninterrupted.parameters, restored.parameters);
        }
    }

    #[test]
    fn malformed_checkpoint_reaches_native_n4mopt_decoder_as_typed_error() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let _runtime = native_runtime();
        let config = native_config();
        let study = MethodsHpoStudy::create(config.clone()).unwrap();
        let mut checkpoint = study.save_checkpoint().unwrap();
        checkpoint.opaque_payload[0] ^= 1;
        checkpoint.payload_sha256 = payload_sha256(&checkpoint.opaque_payload);
        assert!(matches!(
            MethodsHpoStudy::restore(config, &checkpoint),
            Err(HpoError::Native { operation, .. }) if operation == "load_n4mopt"
        ));
    }
}

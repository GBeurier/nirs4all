//! Generic native controller for n4m role estimators (Methods ABI 2.14
//! runtime; N4ME states from ABI 2.13 on).
//!
//! One [`MethodsEstimatorController`] serves each executable role of the n4m
//! manifest (see [`crate::methods::controller_specs`]). A node names its method with the
//! reserved `method_id` parameter; every other parameter is typed by the
//! native manifest JSON (`n4m_method_manifest_json`, the cross-language
//! contract; additive manifest keys are ignored) and checked by libn4m.
//! Fitting, transforms, masks and
//! predictions all run through `n4m::roles::Estimator`; fitted states leave
//! the process only as N4ME bytes owned by the exporting controller.
//!
//! The role controllers of one registration share an invocation-local
//! feature store: a transform or sample-filter output is a `Data` handle whose
//! identity-keyed rows stay inside this store, so a chain such as
//! `exclude -> transform -> model` runs natively without a host callback.
//! Sample filters and their masks apply to training rows only.
//!
//! Model nodes (regressors and classifiers) score the same surfaces as a host
//! model controller: FIT_CV emits the fold-validation OOF block, the in-fold
//! `Train` block and the report-only `TrainPool` block, REFIT the `Final`
//! block, each paired with its identity-keyed targets. Classifiers fit on the
//! integral class ids of their single target column, predict class ids and
//! attest class probabilities on the report-only CV surfaces when their method
//! defines them.

#[path = "affine.rs"]
mod affine;
#[path = "apply_steps.rs"]
mod apply_steps;
#[path = "balance.rs"]
mod balance;
#[path = "failed_rows.rs"]
mod failed_rows;
#[path = "failed_samples.rs"]
mod failed_samples;
#[path = "group_split.rs"]
mod group_split;
#[path = "hosted.rs"]
mod hosted;
#[path = "missing_sources.rs"]
mod missing_sources;
#[path = "missing_values.rs"]
mod missing_values;
#[path = "nearest_class.rs"]
mod nearest_class;
#[path = "one_fit.rs"]
mod one_fit;
#[path = "projection.rs"]
mod projection;
#[path = "row_branch.rs"]
mod row_branch;
#[path = "run_notes.rs"]
mod run_notes;
#[path = "shown_rows.rs"]
mod shown_rows;
#[path = "source_columns.rs"]
mod source_columns;
#[path = "source_forms.rs"]
mod source_forms;
#[path = "stacked.rs"]
mod stacked;
#[path = "step_columns.rs"]
mod step_columns;
#[path = "target.rs"]
mod target;
use crate::methods::{FitDeclarations, MethodsDatasetOperands};
pub(crate) use affine::not_affine;
pub(crate) use apply_steps::apply_steps;
pub(crate) use balance::bin_points;
use failed_samples::rows_error;
use group_split::GroupRows;
use hosted::{fit_place, Fitted, HostNode};
pub(crate) use hosted::{fitted_method_id, is_estimator_artifact};
use missing_sources::Present;
use missing_values::refuse_missing;
use nearest_class::NearestClass;
pub(crate) use nearest_class::NEAREST_CLASS;
use projection::Layout;
pub(crate) use projection::{reads_positions, NativeInputs};
use row_branch::{RowBranch, RowLabels, RowUse};
use run_notes::{FewerFits, RunNote};
pub(crate) use shown_rows::{ModelWidth, ShownSteps, StepCopy, StepRows};
use source_columns::NodeSources;
pub(crate) use step_columns::ReadColumns;
pub(crate) use target::{admit_target_steps, target_state_index, target_unit};
use target::{FittedTarget, TargetSteps};

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use n4m::roles::{self, Estimator, FitInputs, ParamType, ParamValue, Params};
use n4m::{Context, MatrixRef};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::methods::contracts::controller_specs::{
    n4m_controller_id, n4m_host_controller_specs, n4m_role_from_controller_id, N4mRole,
    METHODS_ESTIMATOR_FIT_INPUTS_PARAM, N4M_TAG_CONTROLLERS, N4M_TARGET_CONTROLLER,
};
use crate::methods::host::{
    host_method, host_session, HostTask, HOST_METHOD_KIND, HOST_SEED_PARAM,
};
use crate::methods::{
    MethodsPlsController, MethodsRuntime, METHODS_ABI_MAJOR, METHODS_N4ME_MIN_ABI_MINOR,
    NATIVE_ESTIMATOR_ARTIFACT_KIND, NATIVE_ESTIMATOR_FORMAT_N4ME,
};
use dag_ml_core::class_vocabulary::valid_probability_row;
use dag_ml_core::controller_adapter::HostControllerSpec;
use dag_ml_core::runtime::{
    is_generated_sample_id, refit_artifact_input_key, ArtifactBackend,
    ArtifactMaterializationRequest, ArtifactRef, AugmentationMix, ClassificationProbabilityBlock,
    FitObservation, HandleKind, HandleRef, LineageRecord, NativeEstimatorDescriptorV1, NodeResult,
    NodeTask, NumericMatrix, NumericView, RuntimeController, RuntimeControllerRegistry,
    RuntimeDataProvider, NATIVE_ESTIMATOR_DESCRIPTOR_SCHEMA_VERSION_V1,
    NATIVE_ESTIMATOR_DESCRIPTOR_TYPE_V1,
};
use dag_ml_core::{
    ArtifactId, AugmenterRun, CombinedFilters, ControllerId, DagMlError, FilterMode, GroupValue,
    GroupValues, LineageId, OtherOperator, Phase, PredictionBlock, PredictionLevel,
    PredictionPartition, PredictionUnitId, RegressionTargetBlock, Result, RngPolicy, RunId,
    SampleAugmentation, SampleId, StateBytes, VariantId, VariationScope, COMBINED_FILTERS_PARAM,
    ESTIMATOR_METHOD_PARAM, SAMPLE_AUGMENTATION_PARAM, SPLIT_STEPS_PARAM,
};

/// Reserved node parameter carrying explicit, lineage-recorded unsafe opt-ins.
pub const METHODS_ESTIMATOR_UNSAFE_FLAGS_PARAM: &str = "unsafe_flags";
/// Opt-in allowing an N4ME artifact to embed training rows (kernel/local
/// methods). Without it such methods are refused before any fit.
pub const METHODS_ESTIMATOR_ALLOW_TRAINING_ROWS: &str = "allow_training_rows_in_artifact";

pub use crate::methods::contracts::controller_specs::{
    METHODS_ESTIMATOR_EXECUTABLE_ROLES, METHODS_FEATURE_JOIN_CONTROLLER,
};

/// Native manifests, with the data-only join explicitly stateless. Generic
/// host templates and host-owned feature joins retain their existing policy.
pub fn methods_estimator_controller_registry(
    runtime: &MethodsRuntime,
) -> Result<dag_ml_core::ControllerRegistry> {
    let mut registry = dag_ml_core::ControllerRegistry::new();
    for spec in methods_estimator_host_controller_specs(runtime)? {
        let mut manifest = spec.derive()?;
        if manifest.controller_id.as_str() == METHODS_FEATURE_JOIN_CONTROLLER {
            manifest.fit_scope = dag_ml_core::ControllerFitScope::Stateless;
            manifest.supported_phases = BTreeSet::from([Phase::FitCv, Phase::Refit]);
            manifest.validate()?;
        }
        registry.register(manifest)?;
    }
    Ok(registry)
}

const CAPABILITY_NAMES: [(u64, &str); 10] = [
    (roles::CAP_TRANSFORM, "transform"),
    (roles::CAP_PREDICT, "predict"),
    (roles::CAP_PREDICT_PROBA, "predict_proba"),
    (roles::CAP_DECISION_FUNCTION, "decision_function"),
    (roles::CAP_PREDICT_LABELS, "predict_labels"),
    (roles::CAP_SELECTED_INDICES, "selected_indices"),
    (roles::CAP_APPLY_MASK, "apply_mask"),
    (roles::CAP_SERIALIZABLE, "serializable"),
    (roles::CAP_AFFINE, "affine"),
    (roles::CAP_RETAINS_TRAINING_ROWS, "retains_training_rows"),
];

thread_local! {
    /// Operator-only nanoseconds of the current controller call on this thread.
    static OPERATOR_NS: Cell<u64> = const { Cell::new(0) };
}

/// Run one native Methods operator call under the operator-only clock.
#[cfg(target_arch = "wasm32")]
fn operator_clock<T>(call: impl FnOnce() -> T) -> T {
    let start = js_sys::Date::now();
    let value = call();
    let elapsed = ((js_sys::Date::now() - start) * 1_000_000.) as u64;
    OPERATOR_NS.with(|clock| clock.set(clock.get().saturating_add(elapsed)));
    value
}
#[cfg(not(target_arch = "wasm32"))]
fn operator_clock<T>(call: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let value = call();
    let elapsed = dag_ml_core::runtime::duration_ns(started.elapsed());
    OPERATOR_NS.with(|clock| clock.set(clock.get().saturating_add(elapsed)));
    value
}

/// The name of the record of a task. An identifier holds 128 bytes, so a longer name, as in
/// the inner folds of inner folds, is its digest.
fn lineage_id(task: &NodeTask) -> Result<LineageId> {
    let variant = task.variant_id.as_ref().map_or("base", |id| id.as_str());
    let fold = task.fold_id.as_ref().map_or("full", |id| id.as_str());
    let (node, phase) = (&task.node_plan.node_id, task.phase.as_str());
    let name = format!("lineage:n4m:{node}:{phase}:{variant}:{fold}");
    if name.len() <= 128 {
        return LineageId::new(name);
    }
    LineageId::new(format!("lineage:n4m:{:x}", Sha256::digest(name)))
}

fn native_error(operation: &str, error: n4m::Error) -> DagMlError {
    DagMlError::RuntimeValidation(format!(
        "native Methods estimator {operation} failed: {error}"
    ))
}

/// Whether the method refused these rows or these parameters. Any other status
/// is a problem of the library or of the machine.
#[cfg(not(target_arch = "wasm32"))]
fn refused_by_method(error: &n4m::Error) -> bool {
    use n4m::ErrorKind::*;
    matches!(
        error.kind,
        InvalidArgument
            | ShapeMismatch
            | NumericalFailure
            | ConvergenceFailed
            | Unsupported
            | NotImplemented
    )
}
/// The same statuses in the text of `N4mError`, the class of the JavaScript binding.
#[cfg(target_arch = "wasm32")]
fn refused_by_method(error: &n4m::Error) -> bool {
    let status = error.strip_prefix("n4m error ");
    let status = status.and_then(|text| text.split_once(':'));
    status.is_some_and(|(status, _)| ["1", "3", "7", "8", "10", "11"].contains(&status))
}

/// The text of Methods, without its status.
#[cfg(not(target_arch = "wasm32"))]
fn refusal_text(error: &n4m::Error) -> String {
    error.message.clone()
}
#[cfg(target_arch = "wasm32")]
fn refusal_text(error: &n4m::Error) -> String {
    let text = error.split_once(": ").map(|(_, text)| text);
    text.unwrap_or(error).to_owned()
}

/// The error of a fit, a transform or a prediction. A comparison goes on without
/// a variant that its method refused.
pub(super) fn call_error(
    error: n4m::Error,
    describe: impl Fn(n4m::Error) -> DagMlError,
) -> DagMlError {
    let summary = refused_by_method(&error).then(|| error.to_string());
    describe(error).caused_by_operator(summary)
}

fn operator_error(operation: &str, error: n4m::Error) -> DagMlError {
    call_error(error, |error| native_error(operation, error))
}

fn lock_poisoned(what: &str) -> DagMlError {
    DagMlError::RuntimeValidation(format!("native Methods estimator {what} lock poisoned"))
}

use crate::methods::{N4mManifestMethod as NativeMethod, NativeParam};

impl NativeMethod {
    fn procedure_params(
        &self,
        context: &Context,
        values: &BTreeMap<String, serde_json::Value>,
    ) -> Result<Params> {
        let mut params = Params::new(context, &self.method_id)
            .map_err(|error| native_error("params_create", error))?;
        for (name, value) in values {
            let typed = self.param(name)
                .and_then(NativeParam::native_type)
                .and_then(|kind| param_value(kind, value))
                .ok_or_else(|| DagMlError::RuntimeValidation(format!(
                    "native Methods procedure `{}` has an unknown or ill-typed parameter `{name}`", self.method_id
                )))?;
            params
                .set(name, &typed)
                .map_err(|error| native_error("params_set", error))?;
        }
        Ok(params)
    }

    /// How many columns a step with these parameters gives, before a fit. An error is one that
    /// the fit would give too.
    pub(crate) fn output_columns(
        &self,
        params: &BTreeMap<String, serde_json::Value>,
        columns: usize,
    ) -> dag_ml_core::ColumnAnswer {
        use dag_ml_core::ColumnCount::{AtMost, Exact, Unknown};
        let Ok(context) = Context::new() else {
            return Ok(Unknown);
        };
        // The data of the fit can give a required parameter that the recipe does not have.
        let mut required = self.params.iter().filter(|param| param.required);
        if required.any(|param| !params.contains_key(&param.name)) {
            return Ok(Unknown);
        }
        // The fit says what is wrong with a parameter.
        let Ok(params) = self.procedure_params(&context, params) else {
            return Ok(Unknown);
        };
        match params.output_columns(&context, columns) {
            Ok(roles::OutputColumns::Exact(columns)) => Ok(Exact(columns)),
            Ok(roles::OutputColumns::AtMost(columns)) => Ok(AtMost(columns)),
            Ok(roles::OutputColumns::Unknown) => Ok(Unknown),
            Err(error) if refused_by_method(&error) => Err(refusal_text(&error)),
            Err(_) => Ok(Unknown),
        }
    }
}

impl NativeParam {
    pub(super) fn native_type(&self) -> Option<ParamType> {
        Some(match self.param_type.as_str() {
            "int" => ParamType::Int,
            "double" => ParamType::Double,
            "bool" => ParamType::Bool,
            "enum" => ParamType::Enum,
            "int_array" => ParamType::IntArray,
            "double_array" => ParamType::DoubleArray,
            _ => return None,
        })
    }
}

/// The methods of the configured libn4m, read once from its live manifest.
struct NativeCatalog(BTreeMap<String, Arc<NativeMethod>>);

impl NativeCatalog {
    fn live() -> Result<Self> {
        #[derive(Deserialize)]
        struct Manifest {
            methods: Vec<NativeMethod>,
        }
        let json = roles::manifest_json().map_err(|error| native_error("manifest", error))?;
        let manifest = serde_json::from_str::<Manifest>(&json).map_err(|error| {
            DagMlError::RuntimeValidation(format!(
                "native Methods manifest is not the expected JSON contract: {error}"
            ))
        })?;
        Ok(Self(
            manifest
                .methods
                .into_iter()
                .map(|method| (method.method_id.clone(), Arc::new(method)))
                .collect(),
        ))
    }

    /// The method of Methods, or the one that the host of the session has.
    fn method(&self, method_id: &str) -> Result<Arc<NativeMethod>> {
        if let Some(method) = self.0.get(method_id) {
            return Ok(Arc::clone(method));
        }
        let session = host_session();
        let method = session.map(|session| host_method(&session, method_id));
        let method = method.transpose();
        let method = method.map_err(DagMlError::RuntimeValidation)?.flatten();
        method.map(Arc::new).ok_or_else(|| {
            DagMlError::RuntimeValidation(match method_id.split_once(':') {
                Some((language, _)) => {
                    format!("`{method_id}` needs a `{language}` host that has it")
                }
                None => format!("native Methods manifest has no method `{method_id}`"),
            })
        })
    }
}

fn capability_names(capabilities: u64) -> Vec<String> {
    let mut names = CAPABILITY_NAMES
        .iter()
        .filter(|(bit, _)| capabilities & bit != 0)
        .map(|(_, name)| name.to_string())
        .collect::<Vec<_>>();
    names.sort();
    names
}

/// Controller specs for the methods of the configured libn4m, derived from its
/// live manifest.
pub fn methods_estimator_host_controller_specs(
    _runtime: &MethodsRuntime,
) -> Result<Vec<HostControllerSpec>> {
    let manifest = roles::manifest_json().map_err(|error| native_error("manifest", error))?;
    n4m_host_controller_specs(&manifest)
}

/// Register one controller per executable role, all sharing one feature store
/// and the live native manifest.
pub fn register_methods_estimator_controllers(
    registry: &mut RuntimeControllerRegistry,
    runtime: MethodsRuntime,
) -> Result<()> {
    register_estimators_with_operands(registry, runtime, BTreeMap::new())
}

pub type MethodsOperandBindings = BTreeMap<String, Arc<MethodsDatasetOperands>>;

pub fn register_estimators_with_operands(
    registry: &mut RuntimeControllerRegistry,
    runtime: MethodsRuntime,
    operands: MethodsOperandBindings,
) -> Result<()> {
    register_feature_store(registry, runtime, operands, None).map(drop)
}

pub(crate) fn register_feature_store(
    registry: &mut RuntimeControllerRegistry,
    runtime: MethodsRuntime,
    operands: MethodsOperandBindings,
    prediction_names: Option<Vec<String>>,
) -> Result<FeatureStore> {
    register_host_feature_store(registry, runtime, operands, prediction_names, None, None)
}

/// Bind already materialized host observations to their physical parents.
/// The scheduler still selects the physical fold. Children never enter a
/// validation view or replace the raw population used for model selection.
pub fn register_host_feature_store(
    registry: &mut RuntimeControllerRegistry,
    runtime: MethodsRuntime,
    operands: MethodsOperandBindings,
    prediction_names: Option<Vec<String>>,
    relations: Option<&dag_ml_core::SampleRelationSet>,
    graph: Option<&dag_ml_core::GraphSpec>,
) -> Result<FeatureStore> {
    let mut children = Vec::new();
    if let Some(relations) = relations {
        for row in &relations.records {
            if row.is_augmented && !row.excluded {
                children.push((
                    dag_ml_core::SampleId::new(row.observation_id.as_str())?,
                    row.sample_id.clone(),
                ));
            }
        }
    }
    let steps = graph.iter().flat_map(|graph| &graph.nodes);
    let steps = steps.map(|node| SampleAugmentation::of(&node.params));
    let shared = Arc::new(SharedState {
        children,
        prediction_names,
        operands: RwLock::new((operands, None)),
        augmentations: steps.filter_map(Result::transpose).collect::<Result<_>>()?,
        catalog: NativeCatalog::live()?,
        next_handle: AtomicU64::default(),
        features: Mutex::default(),
        exported: Mutex::default(),
        hydrated: Mutex::default(),
        kept: OnceLock::new(),
        fitted_classes: Mutex::default(),
        row_branches: graph.map(row_branch::row_branches).transpose()?,
        row_labels: RwLock::default(),
        node_sources: graph.map(NodeSources::of).unwrap_or_default(),
        borrowed_fits: Mutex::default(),
        left_out: Mutex::default(),
        components: Mutex::default(),
        starts: Mutex::default(),
        only_fold: OnceLock::new(),
        held_out: OnceLock::new(),
        shown: ShownSteps::asked(),
    });
    for role in METHODS_ESTIMATOR_EXECUTABLE_ROLES {
        registry.register(Box::new(MethodsEstimatorController {
            id: ControllerId::new(n4m_controller_id(role).expect("executable roles have ids"))?,
            role,
            kind: role.node_kind(),
            runtime: runtime.clone(),
            shared: Arc::clone(&shared),
        }))?;
    }
    // Train-only augmenter procedures share the same feature store; they hold
    // no fitted state and export no artifact. Splitter procedures run once in
    // campaign PLAN (`invoke_split`) and never as graph nodes.
    for role in [N4mRole::Augmenter, N4mRole::Splitter] {
        registry.register(Box::new(MethodsEstimatorController {
            id: ControllerId::new(n4m_controller_id(role).expect("procedure roles have ids"))?,
            role,
            kind: role.node_kind(),
            runtime: runtime.clone(),
            shared: Arc::clone(&shared),
        }))?;
    }
    registry.register(Box::new(MethodsEstimatorController {
        id: ControllerId::new(N4M_TARGET_CONTROLLER)?,
        role: N4mRole::Transformer,
        kind: Some(dag_ml_core::NodeKind::YTransform),
        runtime: runtime.clone(),
        shared: Arc::clone(&shared),
    }))?;
    // A filter in a `tag` step marks the rows and passes all of them.
    for id in N4M_TAG_CONTROLLERS {
        registry.register(Box::new(MethodsEstimatorController {
            id: ControllerId::new(id)?,
            role: N4mRole::SampleFilter,
            kind: Some(dag_ml_core::NodeKind::Tag),
            runtime: runtime.clone(),
            shared: Arc::clone(&shared),
        }))?;
    }
    registry.register(Box::new(stacked::PredictionJoin::new(shared.clone())?))?;
    registry.register(Box::new(MethodsFeatureJoinController {
        id: ControllerId::new(METHODS_FEATURE_JOIN_CONTROLLER)?,
        host_ports: graph
            .into_iter()
            .flat_map(|graph| graph.nodes.iter())
            .filter(|node| node.kind == dag_ml_core::NodeKind::FeatureJoin)
            .map(|node| {
                (
                    node.id.clone(),
                    node.ports
                        .inputs
                        .iter()
                        .map(|port| port.name.clone())
                        .collect(),
                )
            })
            .collect(),
        shared: shared.clone(),
    }))?;
    Ok(FeatureStore(shared))
}

fn inspect_estimator_artifact(
    catalog: &NativeCatalog,
    artifact: &ArtifactRef,
    payload: &[u8],
) -> Result<NativeEstimatorDescriptorV1> {
    crate::methods::validate_methods_artifact(artifact)?;
    if artifact.kind != NATIVE_ESTIMATOR_ARTIFACT_KIND {
        return Err(DagMlError::RuntimeValidation(format!(
            "artifact `{}` does not match its native estimator descriptor",
            artifact.id
        )));
    }
    inspect_descriptor(catalog, &artifact.controller_id, payload)
}

fn inspect_descriptor(
    catalog: &NativeCatalog,
    owner_controller: &ControllerId,
    payload: &[u8],
) -> Result<NativeEstimatorDescriptorV1> {
    let context = Context::new().map_err(|error| native_error("context_create", error))?;
    let estimator = Estimator::from_n4me(&context, payload)
        .map_err(|error| native_error("import_n4me", error))?;
    let method_id = estimator
        .method_id()
        .map_err(|error| native_error("method_id", error))?;
    let capabilities = estimator
        .capabilities()
        .map_err(|error| native_error("capabilities", error))?;
    let roles = catalog.method(&method_id)?.roles.clone();
    let mut descriptor = NativeEstimatorDescriptorV1 {
        descriptor_type: NATIVE_ESTIMATOR_DESCRIPTOR_TYPE_V1.to_string(),
        schema_version: NATIVE_ESTIMATOR_DESCRIPTOR_SCHEMA_VERSION_V1,
        artifact_sha256: format!("{:x}", Sha256::digest(payload)),
        owner_controller: owner_controller.clone(),
        format: NATIVE_ESTIMATOR_FORMAT_N4ME.to_string(),
        method_id,
        roles,
        capabilities: capability_names(capabilities),
        descriptor_fingerprint: String::new(),
    };
    descriptor.descriptor_fingerprint = descriptor.compute_fingerprint()?;
    descriptor.validate()?;
    crate::methods::validate_methods_estimator_descriptor(&descriptor)?;
    Ok(descriptor)
}

/// Identity-keyed rows produced by one node. The same fitted state applies
/// to validation and external test rows. Only validation participates in
/// fold selection and the train-pool report.
///
/// After a train augmenter, `fit` holds the augmented fit rows and
/// `fit_scoring` the raw fit rows (same ids, order, targets and masks) carried
/// through every learned transform. Fit-population scoring surfaces (`Train`,
/// `TrainPool`, `Final`) read `fit_scoring`, so no candidate is scored on
/// augmented rows.
struct FeatureSet {
    layout: Layout,
    fit: NumericView,
    validation: Option<NumericView>,
    test: Option<NumericView>,
    fit_scoring: Option<NumericView>,
    /// The fit rows hold targets mixed by an appending augmenter; a
    /// classifier refuses them (no probability-target contract).
    mixed_targets: bool,
    /// Marks of a `tag` step, or the rows that one chain of a branch takes.
    rows: RowUse,
}

impl SharedState {
    fn starts(&self) -> Result<std::sync::MutexGuard<'_, Starts>> {
        self.starts
            .lock()
            .map_err(|_| lock_poisoned("weights of the folds"))
    }

    fn layout(&self, binding: &dag_ml_core::DataBinding, rows: &NumericView) -> Result<Layout> {
        let key = dag_ml_core::data_binding_requirement_key(&binding.node_id, &binding.input_name);
        let operands = self.operands.read();
        let operands = operands.map_err(|_| lock_poisoned("data operands"))?;
        let (operands, masked) = &*operands;
        let data = operands.get(&key).cloned().unwrap_or_default();
        let data = match self.shown.get() {
            Some(shown) => shown.with_columns(data, rows.x.cols),
            None => data,
        };
        let mut layout = Layout::raw(data, rows)?;
        layout.masked = masked.clone();
        Ok(layout)
    }

    /// The copies that the dataset has, each with the row that it copies.
    fn dataset_copies(
        &self,
        binding: &dag_ml_core::DataBinding,
    ) -> Result<BTreeMap<SampleId, SampleId>> {
        let key = dag_ml_core::data_binding_requirement_key(&binding.node_id, &binding.input_name);
        let operands = self.operands.read();
        let operands = operands.map_err(|_| lock_poisoned("data operands"))?;
        Ok(operands
            .0
            .get(&key)
            .map(|own| own.copies.clone())
            .unwrap_or_default())
    }

    /// Whether the target of the run has classes.
    fn learns_classes(&self) -> Result<bool> {
        let operands = self.operands.read();
        let operands = operands.map_err(|_| lock_poisoned("data operands"))?;
        Ok(operands.0.values().any(|own| !own.classes.is_empty()))
    }

    fn input_features(
        &self,
        task: &NodeTask,
        provider: &dyn RuntimeDataProvider,
        port: &str,
        feature_only: bool,
    ) -> Result<Arc<FeatureSet>> {
        let view_name = |partition: &str| format!("data:{port}:{partition}");
        if task
            .node_plan
            .data_bindings
            .iter()
            .any(|binding| binding.input_name == port)
        {
            let mut request = MethodsPlsController::request(task, provider, port, feature_only)?;
            if task.phase == Phase::Refit && request.binding.view_policy.include_refit_test_view {
                request.prediction_view = task.data_views.get(&view_name("test")).cloned();
            }
            let mut parents = Vec::new();
            let copies = self.dataset_copies(&request.binding)?;
            if !(self.children.is_empty() && copies.is_empty())
                && request.fit_view.include_augmented
                && matches!(task.phase, Phase::FitCv | Phase::Refit)
            {
                let ids = request.fit_view.sample_ids.as_mut().ok_or_else(|| {
                    DagMlError::RuntimeValidation("missing physical training ids".into())
                })?;
                let physical = ids.iter().cloned().collect::<BTreeSet<_>>();
                let selected = request
                    .fit_view
                    .extra
                    .get("augmented_cv_train_prediction_ids")
                    .map(|v| serde_json::from_value::<BTreeSet<dag_ml_core::SampleId>>(v.clone()))
                    .transpose()?;
                let children = self.children.iter().map(|(id, parent)| (id, parent));
                for (id, parent) in children.chain(&copies) {
                    if physical.contains(parent)
                        && selected.as_ref().is_none_or(|allowed| allowed.contains(id))
                    {
                        ids.push(id.clone());
                        parents.push(parent.clone());
                    }
                }
            }
            provider.preflight_numeric_view(&request)?;
            let mut data = provider.numeric_view(&request)?;
            if request.feature_only && request.identity.is_none() {
                data.fit.y = None;
                data.fit.y_validity_masks = None;
                data.fit.target_names.clear();
            }
            data.validate_for(&request)?;
            let (validation, test) = if task.phase == Phase::FitCv {
                let test = if let Some(view) = task.data_views.get(&view_name("test")) {
                    request.prediction_view = Some(view.clone());
                    let rows = provider.numeric_prediction_view(&request)?;
                    request.validate_prediction(&data.fit, &rows)?;
                    Some(rows)
                } else {
                    None
                };
                (data.prediction, test)
            } else {
                (
                    None,
                    data.prediction.or_else(|| self.held_out.get().cloned()),
                )
            };
            let mut layout = self.layout(&request.binding, &data.fit)?;
            let fit_scoring = if parents.is_empty() {
                None
            } else {
                let base = data.fit.sample_ids.len() - parents.len();
                layout.append(&data.fit.sample_ids[base..], &parents);
                let mut keep = vec![true; base];
                keep.resize(data.fit.sample_ids.len(), false);
                Some(keep_rows(&data.fit, &keep))
            };
            let features = Arc::new(FeatureSet {
                layout,
                fit: data.fit,
                validation,
                test,
                fit_scoring,
                mixed_targets: false,
                rows: RowUse::Every,
            });
            let features = self.take_rows(task, features)?;
            return self.take_source(task, port, features);
        }
        let node_id = &task.node_plan.node_id;
        let handle = task
            .input_handles
            .get(&format!("data:{port}"))
            .filter(|handle| handle.kind == HandleKind::Data)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "native Methods estimator node `{node_id}` requires a data binding or an upstream n4m data output on `{port}`"
                ))
            })?;
        let features = self
            .features
            .lock()
            .map_err(|_| lock_poisoned("feature store"))?
            .get(&FeatureScope::from_task(task))
            .and_then(|scope| scope.get(handle))
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "native Methods estimator node `{node_id}` input handle {} is not in this registration's feature store",
                    handle.handle
                ))
            })?;
        // A chain of a branch holds some of the rows of its view: the view is
        // the one of the tag node, which holds them all.
        let population = features.rows.whole().unwrap_or(&features);
        let fit_view_ids = task
            .data_views
            .get(&format!("data:{port}"))
            .and_then(|view| view.sample_ids.as_ref())
            .map(|ids| ids.iter().collect::<BTreeSet<_>>());
        if fit_view_ids.is_some_and(|ids| {
            !population
                .fit_scoring
                .as_ref()
                .unwrap_or(&population.fit)
                .sample_ids
                .iter()
                .all(|id| ids.contains(id))
        }) {
            return Err(DagMlError::RuntimeValidation(format!(
                "native Methods estimator node `{node_id}` received fit rows outside its scheduler-selected view"
            )));
        }
        for (partition, rows) in [
            ("validation", &population.validation),
            ("test", &population.test),
        ] {
            let view = task.data_views.get(&view_name(partition));
            if (task.phase == Phase::FitCv || rows.is_some())
                && rows.as_ref().map(|rows| &rows.sample_ids)
                    != view.and_then(|view| view.sample_ids.as_ref())
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "native Methods estimator node `{node_id}` {partition} rows do not match its scheduler-selected view"
                )));
            }
        }
        let features = self.take_rows(task, features)?;
        self.take_source(task, port, features)
    }
}

type FittedClasses =
    Mutex<BTreeMap<(dag_ml_core::NodeId, Phase, Option<dag_ml_core::FoldId>), Vec<i64>>>;

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct FeatureScope {
    run_id: RunId,
    variant_id: Option<VariantId>,
}

impl FeatureScope {
    fn from_task(task: &NodeTask) -> Self {
        Self {
            run_id: task.run_id.clone(),
            variant_id: task.variant_id.clone(),
        }
    }
}

type RemovedBy = (Phase, Option<dag_ml_core::FoldId>, dag_ml_core::NodeId);

#[derive(Default)]
struct ScopedFeatures {
    handles: BTreeMap<u64, (ControllerId, Arc<FeatureSet>)>,
    /// The steps on the target that a model reads, by handle.
    targets: BTreeMap<u64, TargetSteps>,
    /// The training rows that each `exclude` step removed, by fit.
    removed: BTreeMap<RemovedBy, Vec<dag_ml_core::SampleId>>,
    lease: Option<Weak<MethodsRunLease>>,
}

impl ScopedFeatures {
    fn get(&self, handle: &HandleRef) -> Option<Arc<FeatureSet>> {
        self.handles
            .get(&handle.handle)
            .filter(|(owner, _)| owner == &handle.owner_controller)
            .map(|(_, features)| Arc::clone(features))
    }
}

pub(crate) type KeptStates = BTreeMap<dag_ml_core::NodeId, Vec<StateBytes>>;

struct SharedState {
    children: Vec<(dag_ml_core::SampleId, dag_ml_core::SampleId)>,
    // Explicit, unscored outputs (e.g. risk given time + censoring).
    // Only the standalone operation registration can request this.
    prediction_names: Option<Vec<String>>,
    operands: RwLock<(MethodsOperandBindings, Option<SampleId>)>,
    catalog: NativeCatalog,
    next_handle: AtomicU64,
    features: Mutex<BTreeMap<FeatureScope, ScopedFeatures>>,
    exported: Mutex<BTreeMap<ArtifactId, StateBytes>>,
    hydrated: Mutex<BTreeMap<u64, StateBytes>>,
    /// Steps of a saved model that a REFIT loads instead of fitting them.
    kept: OnceLock<KeptStates>,
    // Same node/phase/fold take-once key as the linear classifier hook.
    // Keep it past the scheduler context so the training bank can take it.
    fitted_classes: FittedClasses,
    /// The nodes of the branches that separate rows. None without a signed graph.
    row_branches: Option<BTreeMap<dag_ml_core::NodeId, RowBranch>>,
    row_labels: RwLock<Arc<RowLabels>>,
    node_sources: NodeSources,
    /// The `sample_augmentation` steps of the graph.
    augmentations: Vec<SampleAugmentation>,
    /// Fits of each branch that had no row of their own, for the warnings.
    borrowed_fits: Mutex<BTreeMap<String, BTreeSet<String>>>,
    /// The fits whose `predict_proba` gives no probabilities, by class of the model.
    left_out: Mutex<BTreeMap<String, BTreeSet<String>>>,
    /// The models of components that found fewer, by name and number found.
    components: Mutex<BTreeMap<(String, usize), FewerFits>>,
    /// The state of the fold that the final fit of a node and variant starts from.
    starts: Mutex<Starts>,
    /// The only fold of the run, whose models can be the final models.
    only_fold: OnceLock<one_fit::OnlyFold>,
    /// What the charts of the recipe show.
    shown: OnceLock<Arc<ShownSteps>>,
    /// Spectra to transform with a standalone operation. They have no score or model.
    held_out: OnceLock<NumericView>,
}

impl SharedState {
    /// Bind only the outputs that the scheduler carries to the next trial. Its lease
    /// keeps the rows and target steps alive when the previous trial releases its own.
    fn share_trial_output(
        &self,
        from: (&RunId, &VariantId),
        to: (&RunId, &VariantId),
        outputs: &BTreeMap<String, HandleRef>,
    ) -> Result<()> {
        let scope = |(run, variant): (&RunId, &VariantId)| FeatureScope {
            run_id: run.clone(),
            variant_id: Some(variant.clone()),
        };
        let mut store = self
            .features
            .lock()
            .map_err(|_| lock_poisoned("feature store"))?;
        let (from, to) = (scope(from), scope(to));
        for output in outputs.values() {
            let id = output.handle;
            let source = &store[&from];
            let features = source.handles.get(&id).cloned();
            let targets = source.targets.get(&id).cloned();
            let dest = store.get_mut(&to).expect("leased trial");
            if let Some(features) = features {
                dest.handles.insert(id, features);
            }
            if let Some(targets) = targets {
                dest.targets.insert(id, targets);
            }
        }
        Ok(())
    }
}

type StartKey = (dag_ml_core::NodeId, Option<dag_ml_core::VariantId>);
type Starts = BTreeMap<StartKey, StateBytes>;

fn start_of(task: &NodeTask) -> StartKey {
    (task.node_plan.node_id.clone(), task.variant_id.clone())
}

struct MethodsRunLease {
    shared: Arc<SharedState>,
    scope: FeatureScope,
}

impl std::fmt::Debug for MethodsRunLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("MethodsRunLease").field(&self.scope).finish()
    }
}

impl Drop for MethodsRunLease {
    fn drop(&mut self) {
        let mut store = self
            .shared
            .features
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if store
            .get(&self.scope)
            .and_then(|scope| scope.lease.as_ref())
            .is_some_and(|lease| std::ptr::eq(lease.as_ptr(), self))
        {
            let released = store.remove(&self.scope);
            drop(store);
            drop(released);
        }
    }
}

/// Resolved method of one node task.
struct NodeMethod {
    method_id: String,
    /// The calls of an operator of the host, which has no native parameter.
    host: Option<Arc<HostNode>>,
    info: Arc<NativeMethod>,
    params: Vec<(String, ParamValue)>,
    allow_training_rows: bool,
    target_index: Option<usize>,
    nearest_class: Option<NearestClass>,
    declared: FitDeclarations,
    /// The other filters of an `exclude` step, and how their marks are joined.
    combined: Vec<NodeMethod>,
    combined_mode: FilterMode,
}

impl NodeMethod {
    fn from_task(task: &NodeTask, role: N4mRole, catalog: &NativeCatalog) -> Result<Self> {
        Self::from_params(
            &task.node_plan.params,
            &task.node_plan.node_id,
            role,
            catalog,
        )
        .and_then(|mut method| {
            let params = &task.node_plan.params;
            method.host = HostNode::new(&method.info, params, HostTask::of(task, role))?;
            if !method.combined.is_empty() {
                let others = CombinedFilters::of(params)?.into_iter();
                let others = others.flat_map(|others| others.filters);
                for (filter, other) in method.combined.iter_mut().zip(others) {
                    filter.host =
                        HostNode::new(&filter.info, &other.params, HostTask::of(task, role))?;
                }
            }
            Ok(method)
        })
    }

    fn from_params(
        params: &BTreeMap<String, serde_json::Value>,
        node_id: &dag_ml_core::NodeId,
        role: N4mRole,
        catalog: &NativeCatalog,
    ) -> Result<Self> {
        let invalid = |reason: String| {
            DagMlError::RuntimeValidation(format!(
                "native Methods estimator node `{node_id}` {reason}"
            ))
        };
        let method_id = params
            .get(ESTIMATOR_METHOD_PARAM)
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                invalid(format!(
                    "requires a string `{ESTIMATOR_METHOD_PARAM}` parameter"
                ))
            })?
            .to_string();
        let info = catalog
            .method(&method_id)
            .map_err(|error| invalid(format!("names an unknown method: {error}")))?
            .under(params);
        let hosted = info.kind.as_deref() == Some(HOST_METHOD_KIND);
        if !(hosted || info.kind.as_deref() == Some("estimator")) || !info.roles.contains(&role) {
            return Err(invalid(format!(
                "method `{method_id}` is not a {} estimator",
                role.as_str()
            )));
        }
        let mut allow_training_rows = false;
        if let Some(flags) = params.get(METHODS_ESTIMATOR_UNSAFE_FLAGS_PARAM) {
            for flag in flags.as_array().ok_or_else(|| {
                invalid(format!(
                    "`{METHODS_ESTIMATOR_UNSAFE_FLAGS_PARAM}` must be an array"
                ))
            })? {
                match flag.as_str() {
                    Some(METHODS_ESTIMATOR_ALLOW_TRAINING_ROWS) => allow_training_rows = true,
                    _ => return Err(invalid(format!("has unknown unsafe flag {flag}"))),
                }
            }
        }
        if info.capabilities.contains("retains_training_rows") && !allow_training_rows {
            return Err(invalid(format!(
                "method `{method_id}` retains training rows in its fitted state; set `{METHODS_ESTIMATOR_UNSAFE_FLAGS_PARAM}: [\"{METHODS_ESTIMATOR_ALLOW_TRAINING_ROWS}\"]` to allow it"
            )));
        }
        let target_index = params
            .get("native_target_index")
            .map(|value| {
                value
                    .as_u64()
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or_else(|| {
                        invalid("native_target_index must be a nonnegative integer".into())
                    })
            })
            .transpose()?;
        if target_index.is_some() && !matches!(role, N4mRole::Regressor | N4mRole::Classifier) {
            return Err(invalid(
                "native_target_index is supported only by target model nodes".into(),
            ));
        }
        let declared = FitDeclarations::parse(&info, params)?;
        let others = match role {
            N4mRole::SampleFilter => CombinedFilters::of(params)?,
            _ => None,
        };
        let combined_mode = others.as_ref().map(|others| others.mode);
        let combined = others
            .iter()
            .flat_map(|others| &others.filters)
            .map(|other| Self::from_params(&other.params, node_id, role, catalog))
            .collect::<Result<Vec<_>>>()?;
        let mut typed = Vec::new();
        for (name, value) in params {
            if name == ESTIMATOR_METHOD_PARAM
                || name == dag_ml_core::FILL_MISSING_PARAM
                || (name == COMBINED_FILTERS_PARAM && role == N4mRole::SampleFilter)
                || name == METHODS_ESTIMATOR_UNSAFE_FLAGS_PARAM
                || name == METHODS_ESTIMATOR_FIT_INPUTS_PARAM
                || name == "native_target_index"
                || name == NEAREST_CLASS
                || hosted
            {
                continue;
            }
            let param = info.param(name).ok_or_else(|| {
                invalid(format!("sets unknown parameter `{name}` of `{method_id}`"))
            })?;
            let value = param
                .native_type()
                .and_then(|param_type| param_value(param_type, value))
                .ok_or_else(|| {
                    invalid(format!(
                        "parameter `{name}` is not a {} value",
                        param.param_type
                    ))
                })?;
            typed.push((name.clone(), value));
        }
        Ok(Self {
            method_id,
            host: None,
            info,
            params: typed,
            allow_training_rows,
            target_index,
            nearest_class: NearestClass::of(params)?,
            declared,
            combined,
            combined_mode: combined_mode.unwrap_or_default(),
        })
    }

    /// The method of the node, then the other filters of an `exclude` step.
    fn filters(&self) -> impl Iterator<Item = &Self> {
        std::iter::once(self).chain(&self.combined)
    }

    fn estimator(&self, context: &Context) -> Result<Estimator> {
        let mut params = Params::new(context, &self.method_id)
            .map_err(|error| native_error("params_create", error))?;
        for (name, value) in &self.params {
            params
                .set(name, value)
                .map_err(|error| native_error("params_set", error))?;
        }
        Estimator::new(context, &self.method_id, Some(&params))
            .map_err(|error| native_error("create", error))
    }

    fn supervised(&self) -> bool {
        self.declared.y.is_some()
            || self.declared.labels.is_some()
            || ["y", "labels"]
                .iter()
                .any(|key| self.info.inputs.get(*key).is_some_and(|v| v == "required"))
    }

    /// The rows that a fit on `data` reads, when some have no target. None: every row.
    fn taught(&self, data: &NumericView) -> Result<Option<Vec<bool>>> {
        let masks = data.y_validity_masks.as_ref();
        let masks = masks.filter(|masks| masks.iter().any(|row| row.contains(&false)));
        let Some(masks) = masks.filter(|_| self.supervised()) else {
            return Ok(None);
        };
        if data.target_names.len() != 1 {
            return Err(DagMlError::RuntimeValidation(
                "partial targets require one native model node per target".into(),
            ));
        }
        let taught = masks.iter().map(|row| row[0]).collect::<Vec<_>>();
        if !taught.contains(&true) {
            return Err(DagMlError::RuntimeValidation(
                "native model has no observed training target in this fold".into(),
            ));
        }
        Ok(Some(taught))
    }

    fn target_rows<'a>(&self, data: &'a NumericView) -> Result<Cow<'a, NumericView>> {
        let Some(target) = self.declared.y.as_ref().or(self.declared.labels.as_ref()) else {
            return Ok(Cow::Borrowed(data));
        };
        let index = data
            .target_names
            .iter()
            .position(|name| name == &target.target)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(format!("missing requested target {}", target.target))
            })?;
        if data.target_names.len() == 1 {
            Ok(Cow::Borrowed(data))
        } else {
            target_column(data, index).map(Cow::Owned)
        }
    }

    fn fit(
        &self,
        context: &Context,
        data: &NumericView,
        layout: &Layout,
        scope: projection::Scope<'_>,
    ) -> Result<Fitted> {
        self.fit_from(context, data, layout, scope, None)
    }

    /// Fit from the weights of the fitted state `start`, or from nothing.
    fn fit_from(
        &self,
        context: &Context,
        data: &NumericView,
        layout: &Layout,
        scope: projection::Scope<'_>,
        start: Option<&[u8]>,
    ) -> Result<Fitted> {
        let projected = self.target_rows(data)?;
        let numbers = self
            .nearest_class
            .map(|classes| classes.numbers(&projected));
        let data = numbers.as_ref().unwrap_or(&projected);
        if data.y.is_none() && self.supervised() {
            return Err(DagMlError::RuntimeValidation(format!(
                "native method `{}` requires targets under its parameters, but the fit rows carry none",
                self.method_id
            )));
        }
        let filtered = self.taught(data)?.map(|taught| keep_rows(data, &taught));
        let data = filtered.as_ref().unwrap_or(data);
        if scope.units && self.info.learns_rows() && !self.info.uses("sample_weight") {
            layout.same_units(&self.info.method_id, data)?;
        }
        if let Some(host) = &self.host {
            let mut rows = layout.host_rows(&self.info, &self.declared, data, None)?;
            rows.watch = host.watching_rows(layout, data)?;
            return host.fit(rows, start);
        }
        let mut estimator = self.estimator(context)?;
        layout.invoke(&self.info, &self.declared, data, scope, None, |inputs| {
            let operation = format!("`{}` fit", self.info.method_id);
            let step = |error| rows_error(&operation, error, &data.sample_ids);
            operator_clock(|| estimator.fit(context, inputs)).map_err(step)
        })?;
        Ok(Fitted::Native(estimator))
    }

    fn import(&self, context: &Context, state: &[u8]) -> Result<Fitted> {
        if let Some(host) = &self.host {
            return host.load(state);
        }
        let estimator = Estimator::from_n4me(context, state)
            .map_err(|error| native_error("import_n4me", error))?;
        self.check_imported(context, &estimator)?;
        Ok(Fitted::Native(estimator))
    }

    /// Replay integrity: the imported state has the parameters of this node.
    #[cfg(target_arch = "wasm32")]
    fn check_imported(&self, _: &Context, estimator: &Estimator) -> Result<()> {
        estimator
            .check(&self.method_id, &self.params)
            .map_err(|e| native_error("imported parameters", e))
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn check_imported(&self, context: &Context, estimator: &Estimator) -> Result<()> {
        let imported_id = estimator
            .method_id()
            .map_err(|error| native_error("method_id", error))?;
        let resolved = |estimator: &Estimator| {
            estimator
                .params(context)
                .map_err(|error| native_error("params", error))
        };
        // Under a preset Methods reads a value equal to the default of the method as absent, so
        // the values to find are those that this node resolves to, not those that it names.
        let (found, expected) = (resolved(estimator)?, resolved(&self.estimator(context)?)?);
        let matches = imported_id == self.method_id
            && self.params.iter().all(|(name, _)| {
                found.int_values(name).ok() == expected.int_values(name).ok()
                    && found.double_values(name).ok() == expected.double_values(name).ok()
            });
        if !matches {
            return Err(DagMlError::RuntimeValidation(format!(
                "N4ME state does not match node method `{}` and its parameters",
                self.method_id
            )));
        }
        Ok(())
    }
}

/// Typed native value of a JSON parameter. An integral JSON number is an
/// exact `int`: DAG-ML's numeric generators emit binary64 values, so a swept
/// `3.0` must not be refused where `3` is accepted.
fn param_value(param_type: ParamType, value: &serde_json::Value) -> Option<ParamValue> {
    fn integral(value: &serde_json::Value) -> Option<i64> {
        value.as_i64().or_else(|| {
            value
                .as_f64()
                .filter(|value| value.fract() == 0.0 && value.abs() <= 2f64.powi(53))
                .map(|value| value as i64)
        })
    }
    let ints = || {
        value
            .as_array()?
            .iter()
            .map(integral)
            .collect::<Option<Vec<_>>>()
    };
    let doubles = || {
        value
            .as_array()?
            .iter()
            .map(serde_json::Value::as_f64)
            .collect::<Option<Vec<_>>>()
    };
    Some(match param_type {
        ParamType::Int => ParamValue::Int(integral(value)?),
        ParamType::Double => ParamValue::Double(value.as_f64()?),
        ParamType::Bool => ParamValue::Bool(value.as_bool()?),
        ParamType::Enum => ParamValue::Enum(value.as_str()?.to_string()),
        ParamType::IntArray => ParamValue::IntArray(ints()?),
        ParamType::DoubleArray => ParamValue::DoubleArray(doubles()?),
    })
}

/// A positional augmentation value typed by its live manifest parameter, as
/// the native augmentation dispatcher reads it: `int` requires an exact
/// integer, `bool` exactly 0 or 1 and `enum` an exact index into the declared
/// choices. Returns the typed value and its named JSON form.
fn positional_value(
    param: &NativeParam,
    value: &serde_json::Value,
) -> Option<(ParamValue, serde_json::Value)> {
    let index = || match param_value(ParamType::Int, value)? {
        ParamValue::Int(index) => Some(index),
        _ => None,
    };
    Some(match param.native_type()? {
        ParamType::Int => {
            let n = index()?;
            (ParamValue::Int(n), serde_json::json!(n))
        }
        ParamType::Double => {
            let n = value.as_f64().filter(|n| n.is_finite())?;
            (ParamValue::Double(n), serde_json::json!(n))
        }
        ParamType::Bool => {
            let flag = match index()? {
                0 => false,
                1 => true,
                _ => return None,
            };
            (ParamValue::Bool(flag), serde_json::json!(flag))
        }
        ParamType::Enum => {
            let label = param.choices.get(usize::try_from(index()?).ok()?)?;
            (ParamValue::Enum(label.clone()), serde_json::json!(label))
        }
        ParamType::IntArray | ParamType::DoubleArray => return None,
    })
}

/// Whether each row is a distribution over the classes.
fn is_distribution(classes: &[i64], values: &NumericMatrix) -> bool {
    let is_row = |row: &[f64]| valid_probability_row(row, classes.len());
    values.cols == classes.len() && values.values.chunks(values.cols).all(is_row)
}

/// Class ids of a single integral target column. Class ids cross the ABI
/// unchanged, so a fitted N4ME state predicts the dataset's own labels.
pub(crate) fn class_labels(data: &NumericView, method_id: &str) -> Result<Vec<i64>> {
    let invalid = || {
        DagMlError::RuntimeValidation(format!(
            "`{method_id}` learns whole class numbers of one target: with several targets, name the one to learn in `fit_inputs`, or use a classifier of several targets"
        ))
    };
    let y = data
        .y
        .as_ref()
        .filter(|y| y.cols == 1)
        .ok_or_else(invalid)?;
    y.values
        .iter()
        .map(|value| {
            (value.fract() == 0.0 && value.abs() <= 2f64.powi(53))
                .then_some(*value as i64)
                .ok_or_else(invalid)
        })
        .collect()
}

/// Rows of `first` followed by the rows of `second` it does not already hold.
pub(crate) fn union_rows(first: &NumericView, second: &NumericView) -> NumericView {
    let seen = first.sample_ids.iter().collect::<BTreeSet<_>>();
    let extra = second
        .sample_ids
        .iter()
        .map(|sample_id| !seen.contains(sample_id))
        .collect::<Vec<_>>();
    let second = keep_rows(second, &extra);
    let join = |left: &NumericMatrix, right: &NumericMatrix| NumericMatrix {
        values: [left.values.as_slice(), right.values.as_slice()].concat(),
        rows: left.rows + right.rows,
        cols: left.cols,
    };
    NumericView {
        y_validity_masks: if first.y_validity_masks.is_some() || second.y_validity_masks.is_some() {
            Some(
                [first, &second]
                    .iter()
                    .flat_map(|data| {
                        data.y_validity_masks.clone().unwrap_or_else(|| {
                            vec![vec![true; data.target_names.len()]; data.sample_ids.len()]
                        })
                    })
                    .collect(),
            )
        } else {
            None
        },
        sample_ids: [first.sample_ids.as_slice(), second.sample_ids.as_slice()].concat(),
        x: join(&first.x, &second.x),
        y: first
            .y
            .as_ref()
            .zip(second.y.as_ref())
            .map(|(left, right)| join(left, right)),
        target_names: first.target_names.clone(),
    }
}

fn matrix(values: &NumericMatrix) -> Result<MatrixRef<'_>> {
    MatrixRef::row_major(&values.values, values.rows, values.cols)
        .map_err(|error| native_error("matrix_view", error))
}

fn owned(matrix: n4m::Matrix) -> NumericMatrix {
    NumericMatrix {
        values: matrix.data,
        rows: matrix.rows,
        cols: matrix.cols,
    }
}

fn with_features(dataset: &NumericView, x: NumericMatrix) -> NumericView {
    NumericView {
        y_validity_masks: dataset.y_validity_masks.clone(),
        sample_ids: dataset.sample_ids.clone(),
        x,
        y: dataset.y.clone(),
        target_names: dataset.target_names.clone(),
    }
}

pub(crate) fn keep_rows(dataset: &NumericView, keep: &[bool]) -> NumericView {
    let rows = keep.iter().enumerate().filter(|(_, keep)| **keep);
    pick_rows(dataset, &rows.map(|(row, _)| row).collect::<Vec<_>>())
}

/// The rows at these places. A place can come again.
fn pick_rows(dataset: &NumericView, rows: &[usize]) -> NumericView {
    let pick = |matrix: &NumericMatrix| NumericMatrix {
        values: rows
            .iter()
            .flat_map(|row| &matrix.values[row * matrix.cols..(row + 1) * matrix.cols])
            .copied()
            .collect(),
        rows: rows.len(),
        cols: matrix.cols,
    };
    let masks = dataset.y_validity_masks.as_ref();
    NumericView {
        y_validity_masks: masks.map(|masks| rows.iter().map(|row| masks[*row].clone()).collect()),
        sample_ids: rows
            .iter()
            .map(|row| dataset.sample_ids[*row].clone())
            .collect(),
        x: pick(&dataset.x),
        y: dataset.y.as_ref().map(pick),
        target_names: dataset.target_names.clone(),
    }
}

fn target_column(rows: &NumericView, index: usize) -> Result<NumericView> {
    if index >= rows.target_names.len() {
        return Err(DagMlError::RuntimeValidation(
            "native_target_index exceeds target schema".into(),
        ));
    }
    Ok(NumericView {
        sample_ids: rows.sample_ids.clone(),
        x: rows.x.clone(),
        y: rows.y.as_ref().map(|y| NumericMatrix {
            rows: y.rows,
            cols: 1,
            values: y.values.chunks(y.cols).map(|row| row[index]).collect(),
        }),
        target_names: vec![rows.target_names[index].clone()],
        y_validity_masks: rows
            .y_validity_masks
            .as_ref()
            .map(|masks| masks.iter().map(|row| vec![row[index]]).collect()),
    })
}

/// One augmenter of a `sample_augmentation` step, with its typed parameters.
struct StepAugmenter {
    info: Arc<NativeMethod>,
    declared: FitDeclarations,
    typed: Vec<(String, ParamValue)>,
    /// It mixes `y` too and returns the parents of its rows.
    mixes: bool,
    /// A copy depends on the other rows of the run.
    together: bool,
    /// The step of an operator of a host, and its parameters.
    host: Option<(HostTask, BTreeMap<String, serde_json::Value>)>,
    /// A transformer, whose copies are the transformed rows.
    transformer: Option<NodeMethod>,
}

impl StepAugmenter {
    /// `scope` is the one of the step. An augmenter with a `variation_scope` of its own keeps it.
    fn from_params(
        params: &BTreeMap<String, serde_json::Value>,
        scope: Option<VariationScope>,
        task: &NodeTask,
        catalog: &NativeCatalog,
        append: bool,
        invalid: &impl Fn(String) -> DagMlError,
    ) -> Result<Self> {
        let method_id = params
            .get(ESTIMATOR_METHOD_PARAM)
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                invalid(format!(
                    "requires a string `{ESTIMATOR_METHOD_PARAM}` parameter"
                ))
            })?;
        let info = catalog
            .method(method_id)
            .map_err(|error| invalid(format!("names an unknown method: {error}")))?
            .under(params);
        if info.kind.as_deref() == Some("estimator") && info.roles.contains(&N4mRole::Transformer) {
            let mut params = params.clone();
            params.remove(SAMPLE_AUGMENTATION_PARAM);
            let node = &task.node_plan.node_id;
            let role = N4mRole::Transformer;
            let method = NodeMethod::from_params(&params, node, role, catalog)?;
            return Ok(Self {
                declared: FitDeclarations::parse(&info, &params)?,
                info,
                typed: Vec::new(),
                mixes: false,
                together: false,
                host: None,
                transformer: Some(method),
            });
        }
        let kinds = [Some("procedure"), Some(HOST_METHOD_KIND)];
        if !kinds.contains(&info.kind.as_deref()) || !info.roles.contains(&N4mRole::Augmenter) {
            return Err(invalid(format!(
                "method `{method_id}` is not an augmenter procedure"
            )));
        }
        if info.kind.as_deref() == Some(HOST_METHOD_KIND) {
            let mut params = params.clone();
            params.remove(SAMPLE_AUGMENTATION_PARAM);
            // An operator can have a parameter with this name and other values.
            let own = params.get("variation_scope");
            let own = own.and_then(|own| VariationScope::deserialize(own).ok());
            return Ok(Self {
                declared: FitDeclarations::parse(&info, &params)?,
                info,
                typed: Vec::new(),
                mixes: false,
                // Core does not know if it reads the other rows.
                together: own.or(scope) != Some(VariationScope::Sample),
                host: Some((HostTask::of(task, N4mRole::Augmenter), params)),
                transformer: None,
            });
        }
        // A target-mixing augmenter (Mixup) mixes `y` too: only appended
        // rows can carry those targets, with their native parent lineage.
        let mixes = info.makes_targets();
        if mixes && !append {
            return Err(invalid(format!(
                "method `{method_id}` mixes targets and requires the appending policy"
            )));
        }
        if let Some(name) = params.keys().find(|name| {
            name.as_str() != ESTIMATOR_METHOD_PARAM
                && name.as_str() != SAMPLE_AUGMENTATION_PARAM
                && name.as_str() != METHODS_ESTIMATOR_FIT_INPUTS_PARAM
                && (info.param(name).is_none() || (mixes && name.as_str() == "return_lineage"))
        }) {
            return Err(invalid(format!(
                "sets unknown or DAG-owned parameter `{name}` of `{method_id}`"
            )));
        }
        let declared = FitDeclarations::parse(&info, params)?;
        let mut typed = Vec::new();
        for param in &info.params {
            if mixes && param.name == "return_lineage" {
                typed.push((param.name.clone(), ParamValue::Bool(true)));
                continue;
            }
            let Some(value) = params.get(&param.name) else {
                if param.required {
                    return Err(invalid(format!("requires parameter `{}`", param.name)));
                }
                continue;
            };
            let value = param
                .native_type()
                .and_then(|param_type| param_value(param_type, value))
                .ok_or_else(|| {
                    invalid(format!(
                        "parameter `{}` is not a {} value",
                        param.name, param.param_type
                    ))
                })?;
            typed.push((param.name.clone(), value));
        }
        let own = params.get("variation_scope");
        let own = own.map(VariationScope::deserialize).transpose();
        let scope = own.map_err(|error| invalid(error.to_string()))?.or(scope);
        if info.param("variation_scope").is_some() && !params.contains_key("variation_scope") {
            typed.extend(scope.map(|scope| {
                let scope = match scope {
                    VariationScope::Sample => "sample",
                    VariationScope::Batch => "batch",
                };
                ("variation_scope".into(), ParamValue::Enum(scope.into()))
            }));
        }
        let together = match scope {
            Some(scope) => scope == VariationScope::Batch,
            None => info.capabilities.contains("batch_dependent"),
        };
        Ok(Self {
            info,
            declared,
            typed,
            mixes,
            together,
            host: None,
            transformer: None,
        })
    }

    /// The copies that a transformer, or an operator of a host, makes of `rows`: it learns from
    /// the first `originals` rows of the fit.
    fn transformed(
        &self,
        seed: u64,
        features: &FeatureSet,
        rows: &NumericView,
        originals: usize,
        task: &NodeTask,
    ) -> Result<Option<NumericMatrix>> {
        if let Some(method) = &self.transformer {
            let context = Context::new().map_err(|error| native_error("context_create", error))?;
            let every = pick_rows(&features.fit, &(0..originals).collect::<Vec<_>>());
            let fitted = method.fit(&context, &every, &features.layout, task.into())?;
            let copies = fitted.transform(&context, &rows.x, &rows.sample_ids)?;
            copies.validate("copies of an augmenter")?;
            return Ok(Some(copies));
        }
        let Some((task, params)) = &self.host else {
            return Ok(None);
        };
        let task = HostTask {
            seed: Some(seed),
            ..task.clone()
        };
        // The seed that the user wrote is already the start of this one. Every language
        // takes a seed of 31 bits.
        let seed = seed % (1 << 31);
        let mut params = params.clone();
        for name in ["seed", "random_state"] {
            if self.info.param(name).is_some() {
                params.insert(name.into(), seed.into());
            }
        }
        let node = HostNode::new(&self.info, &params, task)?;
        let node = node.expect("the operator is of a host");
        node.reads(&features.layout)?;
        let every = pick_rows(&features.fit, &(0..originals).collect::<Vec<_>>());
        let layout = &features.layout;
        let every = layout.host_rows(&self.info, &self.declared, &every, None)?;
        let fitted = node.fit(every, None)?;
        // A host has no context of Methods.
        let context = Context::new().map_err(|error| native_error("context_create", error))?;
        let copies = fitted.transform(&context, &rows.x, &rows.sample_ids)?;
        copies.validate_features("copies of a host augmenter")?;
        Ok(Some(copies))
    }

    /// `seed` takes the place of the one that is written.
    fn run(
        &self,
        context: &Context,
        seed: Option<u64>,
        features: &FeatureSet,
        rows: &NumericView,
        task: &NodeTask,
        invalid: &impl Fn(String) -> DagMlError,
    ) -> Result<(NumericMatrix, roles::MethodResult)> {
        let Self { info, declared, .. } = self;
        let method_id = &info.method_id;
        let mut native = Params::new(context, method_id)
            .map_err(|error| native_error("params_create", error))?;
        let seed = seed.map(|seed| ("seed".to_string(), ParamValue::Int(seed as i64)));
        for (name, value) in self.typed.iter().chain(&seed) {
            native
                .set(name, value)
                .map_err(|error| native_error("params_set", error))?;
        }
        let mut masks = rows.y_validity_masks.iter().flatten().flatten();
        if self.mixes && (rows.y.is_none() || masks.any(|v| !*v)) {
            return Err(invalid("mixes targets of target-missing rows".into()));
        }
        let on_wavelengths = features.layout.for_augmenter(info, declared);
        let (layout, order) = match &on_wavelengths {
            Some((layout, order)) => (layout, order.as_ref()),
            None => (&features.layout, None),
        };
        let sorted = order.map(|order| with_features(rows, columns_at(&rows.x, order)));
        let rows = sorted.as_ref().unwrap_or(rows);
        let result = layout.invoke(info, declared, rows, task.into(), None, |inputs| {
            operator_clock(|| roles::run_procedure(context, method_id, Some(&native), inputs))
                .map_err(|error| native_error("augmentation", error))
        })?;
        let x = result.double_matrix("X").map(owned);
        let x = x.map_err(|error| native_error("augmentation_result", error))?;
        let Some(order) = order else {
            return Ok((x, result));
        };
        let mut back = vec![0; order.len()];
        for (at, place) in order.iter().enumerate() {
            back[*place] = at;
        }
        Ok((columns_at(&x, &back), result))
    }
}

/// The columns at these places, in this order.
fn columns_at(x: &NumericMatrix, places: &[usize]) -> NumericMatrix {
    let rows = x.values.chunks(x.cols);
    NumericMatrix {
        values: rows
            .flat_map(|row| places.iter().map(|place| row[*place]))
            .collect(),
        rows: x.rows,
        cols: x.cols,
    }
}

/// Native controller for one n4m role; see the module documentation.
pub struct MethodsEstimatorController {
    id: ControllerId,
    role: N4mRole,
    /// Node kind that this controller serves: the one of the role, `tag` or `y_transform`.
    kind: Option<dag_ml_core::NodeKind>,
    runtime: MethodsRuntime,
    shared: Arc<SharedState>,
}

impl MethodsEstimatorController {
    fn split_method(
        &self,
        params: &BTreeMap<String, serde_json::Value>,
    ) -> Result<Arc<NativeMethod>> {
        let method_id = params
            .get(ESTIMATOR_METHOD_PARAM)
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                DagMlError::CampaignValidation("native split requires a method_id".into())
            })?;
        let method = self.shared.catalog.method(method_id)?.under(params);
        if self.role != N4mRole::Splitter || !method.roles.contains(&N4mRole::Splitter) {
            return Err(DagMlError::CampaignValidation(format!(
                "native method `{method_id}` does not serve this split controller"
            )));
        }
        Ok(method)
    }

    /// The spectra after the steps before the split, which learn from all of its rows. Only the
    /// splitter reads them: each model learns its steps again on its training rows.
    fn before_split<'a>(
        &self,
        task: &dag_ml_core::SplitControllerTask,
        context: &Context,
        rows: &'a NumericView,
        mut layout: Layout,
    ) -> Result<(Cow<'a, NumericView>, Layout)> {
        let mut rows = Cow::Borrowed(rows);
        let steps = task.params.get(SPLIT_STEPS_PARAM);
        let steps = steps.map(|steps| serde_json::from_value::<Vec<OtherOperator>>(steps.clone()));
        for step in steps.transpose()?.into_iter().flatten() {
            let id = step.params[ESTIMATOR_METHOD_PARAM]
                .as_str()
                .unwrap_or_default();
            let info = self.shared.catalog.method(id)?;
            let role = match info.roles.contains(&N4mRole::Transformer) {
                true => N4mRole::Transformer,
                false => N4mRole::Selector,
            };
            let catalog = &self.shared.catalog;
            let node = dag_ml_core::NodeId::new(task.split_id.clone())?;
            let mut method = NodeMethod::from_params(&step.params, &node, role, catalog)?;
            let scope = HostTask {
                node_id: task.split_id.clone(),
                phase: Phase::Plan.as_str().into(),
                role: Some(role.as_str()),
                ..HostTask::default()
            };
            method.host = HostNode::new(&method.info, &step.params, scope)?;
            method.reads(&node, &layout)?;
            let scope = projection::Scope {
                node_id: &task.split_id,
                phase: Phase::Plan,
                fold_id: None,
                params: &step.params,
                units: false,
            };
            let mut fitted = method.fit(context, &rows, &layout, scope)?;
            let taught = method.taught(&*method.target_rows(&rows)?)?;
            let x = match fitted.take_trained(context, &rows, taught.as_deref())? {
                Some(x) => x,
                None => fitted.transform(context, &rows.x, &rows.sample_ids)?,
            };
            layout = match &fitted {
                Fitted::Native(estimator) => layout.transformed(
                    &method.info,
                    method.declared.axis.as_ref(),
                    estimator,
                    context,
                    &rows,
                    x.cols,
                )?,
                Fitted::Host(_) => {
                    let aligned = method.info.capabilities.contains("column_aligned");
                    layout.host_output(aligned && x.cols == rows.x.cols)?
                }
            };
            rows = Cow::Owned(with_features(&rows, x));
        }
        Ok((rows, layout))
    }

    fn terminal_procedures(&self, task: &NodeTask, result: &mut NodeResult) -> Result<()> {
        use dag_ml_core::terminal_procedure::TerminalProcedureResult;
        for request in &task.terminal_procedures {
            let method =
                self.shared
                    .catalog
                    .method(crate::methods::n4m_terminal_procedure_method_id(
                        &request.operator,
                    )?)?;
            if !method.roles.contains(&N4mRole::Generic)
                || !request.role_inputs.is_empty()
                || method
                    .inputs
                    .keys()
                    .any(|key| key != "x" && method.uses(key))
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "native terminal data procedure `{}` requires an X-only generic method",
                    request.operator
                )));
            }
            let handle = result.outputs.get(&request.input_port).ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "native terminal procedure `{}` has no output data on `{}`",
                    request.operator, request.input_port
                ))
            })?;
            let features = self
                .shared
                .features
                .lock()
                .map_err(|_| lock_poisoned("feature store"))?
                .get(&FeatureScope::from_task(task))
                .and_then(|scope| scope.get(handle))
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation("native terminal output is absent".into())
                })?;
            let context = Context::new().map_err(|error| native_error("context_create", error))?;
            let params = method.procedure_params(&context, &request.params)?;
            refuse_missing(&method, &features.layout, &features.fit.x)?;
            let inputs = FitInputs::new(matrix(&features.fit.x)?);
            let output = operator_clock(|| {
                roles::run_procedure(&context, &method.method_id, Some(&params), &inputs)
            })
            .map_err(|error| native_error("terminal procedure", error))?;
            let outputs = crate::procedure_charts::procedure_outputs(&output)
                .map_err(|e| DagMlError::RuntimeValidation(e.to_string()))?;
            result.procedure_results.push(TerminalProcedureResult {
                port_name: request.port_name.clone(),
                sample_ids: features.fit.sample_ids.clone(),
                outputs,
                role_sample_ids: BTreeMap::new(),
            });
        }
        Ok(())
    }

    fn handle(&self, kind: HandleKind) -> HandleRef {
        HandleRef {
            handle: self.shared.next_handle.fetch_add(1, Ordering::SeqCst) + 1,
            kind,
            owner_controller: self.id.clone(),
        }
    }

    fn input_features(
        &self,
        task: &NodeTask,
        provider: &dyn RuntimeDataProvider,
    ) -> Result<Arc<FeatureSet>> {
        let feature_only = task.phase == Phase::Refit
            && task.node_plan.kind.is_data_refit_step()
            && task
                .node_plan
                .data_bindings
                .iter()
                .any(|b| b.input_name == "x")
            && !self.requires_refit_target(&task.node_plan)?;
        stacked::refuse_undelivered(task)?;
        let port = super::residual::feature_port(task);
        let features = self
            .shared
            .input_features(task, provider, port, feature_only)?;
        let features = missing_values::filled(task, features);
        self.shared.stacked(task, features)
    }
    fn emit_features(&self, task: &NodeTask, features: Arc<FeatureSet>) -> Result<HandleRef> {
        self.shared.note_output(task, &features);
        let handle = self.handle(HandleKind::Data);
        self.shared
            .features
            .lock()
            .map_err(|_| lock_poisoned("feature store"))?
            .entry(FeatureScope::from_task(task))
            .or_default()
            .handles
            .insert(handle.handle, (self.id.clone(), features));
        Ok(handle)
    }

    fn refit_artifact(
        &self,
        task: &NodeTask,
        context: &Context,
        estimator: &Fitted,
        method: &NodeMethod,
    ) -> Result<(ArtifactRef, HandleRef)> {
        self.refit_state(task, context, estimator, method, "")
    }

    /// `part` names a state of the node beside its own one.
    fn refit_state(
        &self,
        task: &NodeTask,
        context: &Context,
        estimator: &Fitted,
        method: &NodeMethod,
        part: &str,
    ) -> Result<(ArtifactRef, HandleRef)> {
        if task.phase == Phase::Refit && part.is_empty() {
            self.shared.note_choices(task, &method.info, estimator)?;
        }
        // One REFIT state per node and variant: a multi-variant REFIT (top-k)
        // must never overwrite another variant's exported payload.
        let scope = format!(
            "{}:{}{part}",
            task.node_plan.node_id,
            task.variant_id
                .as_ref()
                .map(|id| id.as_str())
                .unwrap_or("base")
        );
        let fold = task.fold_id.as_ref();
        let (artifact, bytes) = estimator.export(
            context,
            method,
            &self.shared.catalog,
            &self.id,
            &scope,
            fold,
        )?;
        self.shared
            .exported
            .lock()
            .map_err(|_| lock_poisoned("N4ME export"))?
            .insert(artifact.id.clone(), bytes);
        Ok((artifact, self.handle(HandleKind::Model)))
    }

    /// The hydrated N4ME state of this node for PREDICT.
    fn hydrated_estimator(
        &self,
        task: &NodeTask,
        context: &Context,
        method: &NodeMethod,
    ) -> Result<Fitted> {
        self.hydrated_state(task, context, method, None)
    }

    /// The hydrated state of one step on the target, or without `step` of the node itself.
    fn hydrated_state(
        &self,
        task: &NodeTask,
        context: &Context,
        method: &NodeMethod,
        step: Option<usize>,
    ) -> Result<Fitted> {
        let node_id = &task.node_plan.node_id;
        let missing = |what: &str| {
            DagMlError::RuntimeValidation(format!(
                "native Methods estimator node `{node_id}` PREDICT requires {what}"
            ))
        };
        let artifact = task
            .artifact_inputs
            .values()
            .find(|input| {
                input.controller_id == self.id
                    && is_estimator_artifact(&input.artifact)
                    && target_state_index(&input.artifact) == step
            })
            .ok_or_else(|| missing("its retained N4ME artifact reference"))?;
        let handle = task
            .input_handles
            .get(&refit_artifact_input_key(&artifact.artifact.id))
            .ok_or_else(|| missing("a hydrated N4ME handle"))?;
        let bytes = self
            .shared
            .hydrated
            .lock()
            .map_err(|_| lock_poisoned("hydrated N4ME"))?
            .get(&handle.handle)
            .cloned()
            .ok_or_else(|| missing("N4ME bytes hydrated by this controller registration"))?;
        method.import(context, &bytes).map_err(|error| {
            let library = &artifact.artifact.plugin_version;
            match library {
                Some(library) => DagMlError::RuntimeValidation(format!(
                    "the model of step `{node_id}`, written with {library}, does not load: {error}"
                )),
                None => error,
            }
        })
    }

    fn result(
        &self,
        task: &NodeTask,
        method: &NodeMethod,
        outputs: BTreeMap<String, HandleRef>,
        scores: Scores,
        artifacts: impl IntoIterator<Item = (ArtifactRef, HandleRef)>,
    ) -> Result<NodeResult> {
        let mut result = Self::result_with_flags(
            &self.id,
            task,
            outputs,
            scores,
            artifacts,
            method.allow_training_rows,
        )?;
        if let Some(seed) = method.host.as_ref().and_then(|host| host.used_seed()) {
            let metrics = &mut result.lineage.metrics;
            metrics.insert(HOST_SEED_PARAM.into(), seed as f64);
        }
        Ok(result)
    }

    fn result_with_flags(
        id: &ControllerId,
        task: &NodeTask,
        outputs: BTreeMap<String, HandleRef>,
        scores: Scores,
        artifacts: impl IntoIterator<Item = (ArtifactRef, HandleRef)>,
        allow_training_rows: bool,
    ) -> Result<NodeResult> {
        let (artifacts, artifact_handles): (Vec<_>, BTreeMap<_, _>) = artifacts
            .into_iter()
            .map(|(artifact, handle)| (artifact.clone(), (artifact.id, handle)))
            .unzip();
        let unsafe_flags = if allow_training_rows {
            BTreeSet::from([METHODS_ESTIMATOR_ALLOW_TRAINING_ROWS.to_string()])
        } else {
            BTreeSet::new()
        };
        Ok(NodeResult {
            schema_version: None,
            classification_probabilities: scores.classification_probabilities,
            consumed_data_views: std::collections::BTreeMap::new(),
            node_id: task.node_plan.node_id.clone(),
            outputs,
            predictions: scores.predictions,
            observation_predictions: Vec::new(),
            aggregated_predictions: Vec::new(),
            explanations: Vec::new(),
            shape_deltas: Vec::new(),
            artifacts: artifacts.clone(),
            artifact_handles,
            fit_influence_diagnostics: Vec::new(),
            regression_targets: scores.regression_targets,
            procedure_results: Vec::new(),
            operator_elapsed_ns: None,
            rows_without_prediction: scores.failed,
            lineage: LineageRecord {
                record_id: lineage_id(task)?,
                run_id: task.run_id.clone(),
                node_id: task.node_plan.node_id.clone(),
                phase: task.phase,
                controller_id: id.clone(),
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
                unsafe_flags,
                metrics: match (scores.fit_total_rows, scores.fit_observed_rows) {
                    (Some(total), Some(observed)) => BTreeMap::from([
                        ("native_fit_rows".into(), total as f64),
                        ("native_observed_target_rows".into(), observed as f64),
                    ]),
                    _ => BTreeMap::new(),
                },
                loss_attestations: Vec::new(),
                early_stopping_records: Vec::new(),
                fit_observation: None,
                target_domain: None,
            },
        })
    }

    /// The states that this REFIT loads for the node.
    fn kept(&self, task: &NodeTask) -> &[StateBytes] {
        let kept = self.shared.kept.get();
        kept.and_then(|states| states.get(&task.node_plan.node_id))
            .map_or(&[], Vec::as_slice)
    }

    fn transform(
        &self,
        task: &NodeTask,
        method: &NodeMethod,
        features: &Arc<FeatureSet>,
    ) -> Result<NodeResult> {
        let context = Context::new().map_err(|error| native_error("context_create", error))?;
        let present = Present::of(task, features)?;
        let features = present.as_ref().map_or(&**features, |rows| &rows.features);
        method.reads(&task.node_plan.node_id, &features.layout)?;
        let (mut estimator, artifact) = match task.phase {
            Phase::FitCv | Phase::Refit => {
                let estimator = match self.kept(task).first() {
                    Some(state) => method.import(&context, state)?,
                    None => method.fit(&context, &features.fit, &features.layout, task.into())?,
                };
                let artifact = task
                    .stores_model()
                    .then(|| self.refit_artifact(task, &context, &estimator, method))
                    .transpose()?;
                (estimator, artifact)
            }
            Phase::Predict => (self.hydrated_estimator(task, &context, method)?, None),
            phase => return Err(unsupported_phase(task, phase)),
        };
        // ABI 2.28 exposes row-aware application on RolePipeline. Reuse
        // the fitted state, never refit on the new observations.
        let row_aware =
            if method.declared.external_parameter.is_some() && task.phase != Phase::Predict {
                let estimator = estimator.native()?;
                let params = estimator
                    .params(&context)
                    .map_err(|e| native_error("params", e))?;
                let mut pipeline =
                    roles::RolePipeline::new(&context, &[(&method.method_id, Some(&params))])
                        .map_err(|e| native_error("row transform", e))?;
                let state = estimator
                    .to_n4me(&context, method.allow_training_rows)
                    .map_err(|e| native_error("row transform export", e))?;
                pipeline
                    .import_states(&context, &[&state])
                    .map_err(|e| native_error("row transform import", e))?;
                Some(pipeline)
            } else {
                None
            };
        self.shared.note_borrowed_fit(task, &method.info, features);
        let taught = method.taught(&*method.target_rows(&features.fit)?);
        let trained = estimator.take_trained(&context, &features.fit, taught?.as_deref())?;
        // The next steps learn from these rows, and the training score reads those of `transform`.
        let raw = trained.is_some().then_some(&features.fit);
        let apply = |dataset: &NumericView| -> Result<NumericView> {
            // A partition can have no row for this chain of a branch, or in this source.
            let some_rows = features.rows.whole().is_some() || present.is_some();
            if dataset.sample_ids.is_empty() && some_rows {
                return Ok(dataset.clone());
            }
            refuse_missing(&method.info, &features.layout, &dataset.x)?;
            let transformed = if let (Some(pipeline), Some(spec)) =
                (&row_aware, &method.declared.external_parameter)
            {
                let values = features.layout.numbers(spec, dataset, false)?;
                let x = matrix(&dataset.x)?;
                operator_clock(|| {
                    pipeline.transform_with_inputs(
                        &context,
                        &FitInputs::new(x).external_parameter(&values),
                        None,
                    )
                })
                .map(owned)
                .map_err(|error| rows_error("transform", error, &dataset.sample_ids))?
            } else {
                estimator.transform(&context, &dataset.x, &dataset.sample_ids)?
            };
            if method.host.is_none() {
                transformed.validate("transform output")?;
            }
            let output = with_features(dataset, transformed);
            let label = format!(
                "output of `{}` at step `{}`",
                method.method_id, task.node_plan.node_id
            );
            output.validate(&label, false)?;
            Ok(output)
        };
        // Fitted on (possibly augmented) fit rows; the same learned state
        // transforms the raw scoring view and the prediction rows.
        let fit = match trained {
            Some(rows) => with_features(&features.fit, rows),
            None => apply(&features.fit)?,
        };
        let mut scores = Scores::default();
        let mut output = FeatureSet {
            layout: match &estimator {
                _ if fit.sample_ids.is_empty() => features.layout.stepped(),
                Fitted::Native(estimator) => features.layout.transformed(
                    &method.info,
                    method.declared.axis.as_ref(),
                    estimator,
                    &context,
                    &features.fit,
                    fit.x.cols,
                )?,
                Fitted::Host(_) => {
                    let aligned = method.info.capabilities.contains("column_aligned");
                    let same_width = features.fit.x.cols == fit.x.cols;
                    features.layout.host_output(aligned && same_width)?
                }
            },
            fit,
            validation: features.validation.as_ref().map(apply).transpose()?,
            test: (features.test.as_ref())
                .map(|rows| scores.on_test_rows(task, rows, &features.fit, apply))
                .transpose()?
                .map(|(rows, _)| rows),
            fit_scoring: (features.fit_scoring.as_ref().or(raw))
                .map(apply)
                .transpose()?,
            mixed_targets: features.mixed_targets,
            rows: features.rows.after_transform(),
        };
        if let Some(present) = &present {
            let mut width = output.fit.x.cols;
            if output.fit.sample_ids.is_empty() {
                // None of the new samples has this source: one made row gives the width.
                let x = NumericMatrix {
                    values: (1..=width).map(|value| value as f64).collect(),
                    rows: 1,
                    cols: width,
                };
                let id = SampleId::new("width")?;
                width = estimator.transform(&context, &x, &[id])?.cols;
            }
            output = present.put_back(output, width);
        }
        let output = Arc::new(output);
        let outputs = BTreeMap::from([("x_out".to_string(), self.emit_features(task, output)?)]);
        self.result(task, method, outputs, scores, artifact)
    }

    /// Which training rows a fitted filter keeps.
    fn kept_training_rows(
        &self,
        task: &NodeTask,
        method: &NodeMethod,
        features: &FeatureSet,
        context: &Context,
        estimator: &Fitted,
    ) -> Result<Vec<bool>> {
        // Masked placeholder targets are never observations. As in
        // `fit`, a required target restricts judgement to observed
        // rows (masked rows pass unchanged; the downstream fit omits
        // them) and an optional target is omitted when partial.
        let judged_rows = method.target_rows(&features.fit)?;
        let partial = judged_rows
            .y_validity_masks
            .as_ref()
            .filter(|masks| masks.iter().any(|row| row.contains(&false)));
        let y_required = method.supervised();
        let apply = |rows: &NumericView, with_y: bool| -> Result<Vec<bool>> {
            let y = with_y
                .then(|| features.layout.targets(&method.info, rows))
                .flatten();
            estimator.mask(context, &features.layout, rows, y.as_deref())
        };
        match partial {
            Some(masks) if y_required => {
                let observed = masks.iter().map(|row| row[0]).collect::<Vec<_>>();
                let rows = keep_rows(&judged_rows, &observed);
                let judged = apply(&rows, true)?;
                if judged.len() != rows.sample_ids.len() {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "native Methods sample filter `{}` returned a mask of the wrong length",
                        task.node_plan.node_id
                    )));
                }
                let mut judged = judged.into_iter();
                Ok(observed
                    .iter()
                    .map(|&is_observed| !is_observed || judged.next().unwrap_or(false))
                    .collect())
            }
            Some(_) => apply(&features.fit, false),
            None => apply(&judged_rows, method.info.uses("y")),
        }
    }

    fn sample_filter(
        &self,
        task: &NodeTask,
        method: &NodeMethod,
        features: &Arc<FeatureSet>,
    ) -> Result<NodeResult> {
        let (output, observation) = match task.phase {
            Phase::FitCv | Phase::Refit => {
                let context =
                    Context::new().map_err(|error| native_error("context_create", error))?;
                // Every filter learns from the measured rows that enter the step. The copies
                // follow the rows that they come from.
                let measured = features.measured();
                let judged = measured.as_ref().unwrap_or(features.as_ref());
                let kept = |filter: &NodeMethod| {
                    let estimator =
                        filter.fit(&context, &judged.fit, &judged.layout, task.into())?;
                    self.kept_training_rows(task, filter, judged, &context, &estimator)
                };
                let mut keep = kept(method)?;
                for other in &method.combined {
                    method.combined_mode.join(&mut keep, &kept(other)?);
                }
                if !keep.contains(&true) {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "the filter `{}` of `exclude` removed every training row: choose another threshold",
                        method.method_id
                    )));
                }
                let measured_keep = keep.clone();
                if measured.is_some() {
                    let ids = judged.fit.sample_ids.iter().zip(&keep);
                    let removed = ids.filter(|(_, keep)| !**keep).map(|(id, _)| id);
                    let removed = removed.map(SampleId::as_str).collect::<BTreeSet<_>>();
                    let copies = &features.fit.sample_ids[keep.len()..];
                    let row = |id| features.layout.copied_row(id);
                    let stays = |id| row(id).is_none_or(|row| !removed.contains(row));
                    keep.extend(copies.iter().map(stays));
                }
                // The raw scoring view shares ids and order with the fit rows,
                // so the same keep mask removes the same samples from both.
                let fit_scoring = features
                    .fit_scoring
                    .as_ref()
                    .map(|raw| {
                        if raw.sample_ids != judged.fit.sample_ids {
                            return Err(DagMlError::RuntimeValidation(format!(
                                "native Methods sample filter `{}` raw scoring rows disagree with its fit rows",
                                task.node_plan.node_id
                            )));
                        }
                        Ok(keep_rows(raw, &measured_keep))
                    })
                    .transpose()?;
                self.shared.note_removed(task, features, &keep);
                let fit = keep_rows(&features.fit, &keep);
                // The copies of the dataset are not rows of the fit view.
                let given = &features.layout.data.copies;
                let rows = features.fit.sample_ids.iter().zip(&keep);
                let removed = rows.filter(|(id, keep)| !**keep && !given.contains_key(*id));
                let removed_sample_ids = removed.map(|(id, _)| id.clone()).collect::<Vec<_>>();
                let node_id = task.node_plan.node_id.clone();
                self.shared
                    .features
                    .lock()
                    .map_err(|_| lock_poisoned("feature store"))?
                    .entry(FeatureScope::from_task(task))
                    .or_default()
                    .removed
                    .insert(
                        (task.phase, task.fold_id.clone(), node_id),
                        removed_sample_ids.clone(),
                    );
                let output = Arc::new(FeatureSet {
                    layout: features.layout.clone(),
                    fit,
                    validation: features.validation.clone(),
                    test: features.test.clone(),
                    fit_scoring,
                    mixed_targets: features.mixed_targets,
                    rows: RowUse::Every,
                });
                (
                    output,
                    Some(FitObservation::SampleFilter { removed_sample_ids }),
                )
            }
            // Sample filters are train-only: inference rows pass unchanged.
            Phase::Predict => (Arc::clone(features), None),
            phase => return Err(unsupported_phase(task, phase)),
        };
        let outputs = BTreeMap::from([("x_out".to_string(), self.emit_features(task, output)?)]);
        let mut result = self.result(task, method, outputs, Scores::default(), None)?;
        result.lineage.fit_observation = observation;
        Ok(result)
    }

    /// Train-only augmentation of the actual FIT_CV/REFIT fit rows by one live
    /// Methods augmenter procedure. Omitted values retain native defaults. Rows keep their ids, order, targets and masks; the first
    /// augmenter keeps the raw rows as the scoring view. PREDICT passes rows
    /// unchanged; there is no state and no artifact.
    fn augment(&self, task: &NodeTask, features: &Arc<FeatureSet>) -> Result<NodeResult> {
        let node_id = &task.node_plan.node_id;
        let invalid = |reason: String| {
            DagMlError::RuntimeValidation(format!(
                "native Methods augmenter node `{node_id}` {reason}"
            ))
        };
        let params = &task.node_plan.params;
        // The declared policy is the mode (B3): exactly two pairs, no default.
        use dag_ml_core::policy::AugmentationScope::{None as NoScope, TrainOnly};
        let policy = task
            .node_plan
            .shape_plan
            .as_ref()
            .map(|shape| &shape.augmentation_policy);
        let append = match policy.map(|policy| (policy.sample_scope, policy.feature_scope)) {
            Some((NoScope, TrainOnly)) => false,
            Some((TrainOnly, NoScope)) => true,
            _ => {
                return Err(invalid(
                    "requires an explicit augmentation policy: sample_scope `none` with feature_scope `train_only` perturbs the fit rows in place; sample_scope `train_only` with feature_scope `none` appends one generated row per fit row".into(),
                ))
            }
        };
        if append
            && policy.is_some_and(|policy| {
                !policy.require_origin_id
                    || !policy.inherit_group
                    || !policy.inherit_target
                    || !policy.unsafe_flags.is_empty()
            })
        {
            return Err(invalid(
                "appends rows that always keep their origin, group and target; unsafe augmentation flags are refused".into(),
            ));
        }
        let step = SampleAugmentation::of(params)?;
        let others = step.iter().flat_map(|step| &step.augmenters);
        let every = std::iter::once(params).chain(others.map(|other| &other.params));
        let catalog = &self.shared.catalog;
        let scope = step.as_ref().and_then(|step| step.variation_scope);
        let augmenters = every
            .map(|params| {
                StepAugmenter::from_params(params, scope, task, catalog, append, &invalid)
            })
            .collect::<Result<Vec<_>>>()?;
        // It is alone in its step.
        let mixes = augmenters.iter().any(|augmenter| augmenter.mixes);
        let mut observation = None;
        let output = match task.phase {
            Phase::FitCv | Phase::Refit => {
                let fit = &features.fit;
                let copied = &features.layout.data.copies;
                let view = task.data_views.get("data:x");
                let view = view.and_then(|view| view.sample_ids.as_ref());
                let rows = fit.sample_ids.iter();
                let rows = rows.filter(|id| !copied.contains_key(*id));
                if append && !view.is_some_and(|ids| rows.eq(ids)) {
                    return Err(invalid(
                        "appends rows only over its complete ordered fit view".into(),
                    ));
                }
                let context =
                    Context::new().map_err(|error| native_error("context_create", error))?;
                // The copies of an earlier step come after the originals. They are not copied.
                let copy = |id: &SampleId| copied.contains_key(id) || is_generated_sample_id(id);
                let own = |id: &&SampleId| !append || !copy(id);
                let originals = fit.sample_ids.iter().take_while(own).count();
                let runs = match &step {
                    Some(step) => {
                        let labels = self.shared.balance_rows(&context, step, fit, originals)?;
                        let together = augmenters.iter().map(|one| one.together);
                        let together = together.collect::<Vec<_>>();
                        step.runs(params, &fit.sample_ids[..originals], &labels, &together)?
                    }
                    None => vec![AugmenterRun {
                        augmenter: 0,
                        seed: 0,
                        origins: (0..originals).collect(),
                    }],
                };
                let (mut values, mut targets) = (Vec::new(), Vec::new());
                let mut mixing = mixes.then(Vec::new);
                // Each source is changed alone, with the same draws. A mix takes whole rows.
                let sources = self.shared.sources_apart(node_id, features, mixes)?;
                if augmenters.iter().any(|augmenter| augmenter.host.is_none()) {
                    source_forms::refuse_forms(node_id, &features.layout, "is of Methods")?;
                }
                let presence = features.layout.sources.iter().any(|source| source.presence);
                let presence = presence && sources.len() > 1;
                for run in &runs {
                    let augmenter = &augmenters[run.augmenter];
                    let seed = step.as_ref().map(|_| run.seed);
                    let mut parts = Vec::with_capacity(sources.len());
                    let mut made = None;
                    for source in &sources {
                        let rows = pick_rows(&source.fit, &run.origins);
                        let x = match augmenter
                            .transformed(run.seed, source, &rows, originals, task)?
                        {
                            Some(x) => x,
                            None => {
                                let (x, result) =
                                    augmenter.run(&context, seed, source, &rows, task, &invalid)?;
                                made = Some(result);
                                x.validate("copies of an augmenter")?;
                                x
                            }
                        };
                        if (x.rows, x.cols) != (rows.x.rows, rows.x.cols) {
                            return Err(invalid(format!(
                                "returned a {}x{} matrix for {}x{} fit rows; augmentation generates one row per fit row",
                                x.rows, x.cols, rows.x.rows, rows.x.cols
                            )));
                        }
                        parts.push(x);
                    }
                    for row in 0..run.origins.len() {
                        for x in &parts {
                            values.extend(&x.values[row * x.cols..(row + 1) * x.cols]);
                            values.extend(presence.then_some(1.0));
                        }
                    }
                    if let (Some(mixing), Some(result)) = (&mut mixing, &made) {
                        let rows = pick_rows(fit, &run.origins);
                        let entry = |name: &str| {
                            result
                                .double_matrix(name)
                                .map(owned)
                                .map_err(|error| native_error("augmentation_result", error))
                        };
                        let y = entry("Y")?;
                        let partners = result
                            .int64_vector("partner_indices")
                            .map_err(|error| native_error("augmentation_lineage", error))?;
                        let weights = entry("primary_weights")?;
                        if partners.len() != rows.sample_ids.len()
                            || weights.values.len() != rows.sample_ids.len()
                            || rows
                                .y
                                .as_ref()
                                .is_none_or(|own| y.rows != own.rows || y.cols != own.cols)
                        {
                            return Err(invalid(
                                "returned mixed targets or parent lineage misaligned with its fit rows".into(),
                            ));
                        }
                        let parents = partners
                            .iter()
                            .zip(&weights.values)
                            .map(|(partner, weight)| {
                                usize::try_from(*partner)
                                    .ok()
                                    .and_then(|row| rows.sample_ids.get(row))
                                    .map(|partner| AugmentationMix {
                                        partner: partner.clone(),
                                        primary_weight: *weight,
                                    })
                                    .ok_or_else(|| {
                                        invalid(format!(
                                            "named partner row {partner} outside its fit rows"
                                        ))
                                    })
                            })
                            .collect::<Result<Vec<_>>>()?;
                        targets.extend(y.values);
                        mixing.extend(parents);
                    }
                }
                let raw = features.fit_scoring.clone().unwrap_or_else(|| fit.clone());
                let mut layout = features.layout.clone();
                let augmented = if append {
                    // A copy has the target of its original, or the mixed one.
                    let origins = runs.iter().flat_map(|run| run.origins.iter().copied());
                    let rows = (0..fit.x.rows).chain(origins).collect::<Vec<_>>();
                    let mut appended = pick_rows(fit, &rows);
                    appended.x.values.truncate(fit.x.values.len());
                    appended.x.values.extend(values);
                    if let (true, Some(y)) = (mixes, &mut appended.y) {
                        y.values.truncate(y.values.len() - targets.len());
                        y.values.extend(targets);
                    }
                    let origins = appended.sample_ids.split_off(fit.x.rows);
                    let generated = dag_ml_core::runtime::generated_sample_ids(
                        node_id,
                        &origins,
                        mixing.as_deref(),
                    )?;
                    if !mixes {
                        layout.append(&generated, &origins);
                    }
                    let operators = runs.iter().flat_map(|run| {
                        let method = &augmenters[run.augmenter].info.method_id;
                        std::iter::repeat_n(method.as_str(), run.origins.len())
                    });
                    let copies = generated.iter().zip(&origins).zip(operators);
                    let copies = copies.map(|((copy, origin), method)| (copy, origin, method));
                    self.shared.note_copies(task, copies);
                    appended.sample_ids.extend(generated);
                    #[cfg(target_arch = "wasm32")]
                    if crate::bridge::observing() && !origins.is_empty() {
                        let copies = (fit.x.rows..appended.x.rows).collect::<Vec<_>>();
                        let copies = pick_rows(&appended, &copies);
                        crate::bridge::call("augmentation",&[serde_json::json!({
                            "method_id":params.get(ESTIMATOR_METHOD_PARAM),"seed":params.get("seed"),"node_id":node_id,
                            "phase":task.phase,"fold_id":task.fold_id,"calibration_ids":origins,
                            "evaluation_ids":features.validation.as_ref().or(features.test.as_ref()).map(|p|&p.sample_ids),
                            "mixing":mixing
                        }).to_string().into(),matrix(&copies.x)?.into(), copies.y.as_ref().map(matrix).transpose()?.map(Into::into).unwrap_or_default()]).map_err(invalid)?;
                    }
                    if !origins.is_empty() {
                        observation = Some(FitObservation::SampleAugmentation {
                            generated_count: origins.len(),
                            mixing,
                            origins: step.is_some().then_some(origins),
                        });
                    }
                    appended
                } else {
                    let (rows, cols) = (fit.x.rows, fit.x.cols);
                    with_features(fit, NumericMatrix { values, rows, cols })
                };
                augmented.validate("augmentation output", false)?;
                Arc::new(FeatureSet {
                    layout,
                    fit: augmented,
                    validation: features.validation.clone(),
                    test: features.test.clone(),
                    fit_scoring: Some(raw),
                    mixed_targets: features.mixed_targets || mixes,
                    rows: RowUse::Every,
                })
            }
            Phase::Predict => Arc::clone(features),
            phase => return Err(unsupported_phase(task, phase)),
        };
        let outputs = BTreeMap::from([("x_out".to_string(), self.emit_features(task, output)?)]);
        let mut result =
            Self::result_with_flags(&self.id, task, outputs, Scores::default(), None, false)?;
        result.lineage.fit_observation = observation;
        Ok(result)
    }

    /// Regressor and classifier nodes: fit (or hydrate), then score every
    /// surface of the phase (see the module documentation).
    fn model(
        &self,
        task: &NodeTask,
        method: &NodeMethod,
        features: &FeatureSet,
        prediction_ports: &[String],
    ) -> Result<NodeResult> {
        if self.role == N4mRole::Classifier && features.mixed_targets {
            return Err(DagMlError::RuntimeValidation(format!(
                "native classifier `{}` refuses rows with mixed class targets",
                task.node_plan.node_id
            )));
        }
        let group_model = self.shared.is_group_model(task, features)?;
        let outputs = prediction_ports.iter();
        let outputs = outputs.map(|port| (port.clone(), self.handle(HandleKind::Prediction)));
        let outputs = outputs.collect::<BTreeMap<_, _>>();
        if group_model && task.phase == Phase::Predict && features.fit.sample_ids.is_empty() {
            return self.result(task, method, outputs, Scores::default(), None);
        }
        self.shared.note_width(task, features);
        let whole = features.rows.whole().filter(|_| group_model).cloned();
        let selected;
        let features = if let Some(index) = method.target_index {
            let project = |rows: &NumericView| {
                if matches!(task.phase, Phase::Predict | Phase::Explain)
                    && rows.y.is_none()
                    && rows.target_names.len() == 1
                {
                    // The inference cohort already carries the selected bound
                    // target name; there is no target column left to project.
                    Ok(rows.clone())
                } else {
                    target_column(rows, index)
                }
            };
            selected = FeatureSet {
                layout: features.layout.clone(),
                fit: project(&features.fit)?,
                validation: features.validation.as_ref().map(project).transpose()?,
                test: features.test.as_ref().map(project).transpose()?,
                fit_scoring: features.fit_scoring.as_ref().map(project).transpose()?,
                mixed_targets: features.mixed_targets,
                rows: RowUse::Every,
            };
            &selected
        } else {
            features
        };
        let context = Context::new().map_err(|error| native_error("context_create", error))?;
        // The model fits on `fit` (augmented after a train augmenter) and
        // scores the fit population on its raw rows.
        let scoring = features.fit_scoring.as_ref().unwrap_or(&features.fit);
        // The learner of a residual model fits the residuals. Its scores stay on
        // the observed target, as those of its base.
        let residuals = super::residual::residual_rows(task, &features.fit)?;
        let fit = residuals.as_ref().unwrap_or(&features.fit);
        let steps = self.target_steps(task)?;
        let (learned, target) = match (task.phase, whole) {
            // The steps on the target are before the branch: they learn from every group.
            (Phase::FitCv | Phase::Refit, Some(whole)) if !steps.is_empty() => {
                let every = method.target_index.map_or_else(
                    || Ok(whole.fit.clone()),
                    |index| target_column(&whole.fit, index),
                )?;
                let rows = (&every, &whole.layout);
                let (every, target) = FittedTarget::fit(&context, &steps, rows, self.kept(task))?;
                let own = fit.sample_ids.iter().collect::<BTreeSet<_>>();
                let learned = every.map(|every| {
                    let keep = every.sample_ids.iter().map(|id| own.contains(id));
                    let y = keep_rows(&every, &keep.collect::<Vec<_>>()).y;
                    NumericView { y, ..fit.clone() }
                });
                (learned, target)
            }
            (Phase::FitCv | Phase::Refit, _) => {
                FittedTarget::fit(&context, &steps, (fit, &features.layout), self.kept(task))?
            }
            _ => (None, self.hydrated_target(task, &context, &steps)?),
        };
        self.shared
            .note_targets(task, &context, method.target_index, &target.0)?;
        let fit = learned.as_ref().unwrap_or(fit);
        let (estimator, mut surfaces) = match task.phase {
            Phase::FitCv => {
                let estimator = method.fit(&context, fit, &features.layout, task.into())?;
                if task.warm_start_fold.is_some() {
                    let weights = estimator.weights()?;
                    self.shared.starts()?.insert(start_of(task), weights);
                }
                self.shared.keep_fold_model(task, method, fit, || {
                    // A reused holdout model loses its fit result on export to N4ME.
                    self.shared.note_choices(task, &method.info, &estimator)?;
                    Ok(estimator
                        .export(&context, method, &self.shared.catalog, &self.id, "", None)?
                        .1)
                })?;
                let one = self.role == N4mRole::Classifier && fit.target_names.len() == 1;
                if let Some(classes) = one.then(|| estimator.classes()).transpose()?.flatten() {
                    self.shared
                        .fitted_classes
                        .lock()
                        .map_err(|_| lock_poisoned("fitted class domain"))?
                        .insert(
                            (
                                task.node_plan.node_id.clone(),
                                task.phase,
                                task.fold_id.clone(),
                            ),
                            classes,
                        );
                }
                let mut surfaces = Vec::new();
                if let Some(validation) = &features.validation {
                    surfaces.push((Cow::Borrowed(validation), PredictionPartition::Validation));
                }
                if let Some(test) = &features.test {
                    surfaces.push((Cow::Borrowed(test), PredictionPartition::Test));
                }
                surfaces.push((Cow::Borrowed(scoring), PredictionPartition::Train));
                // Report-only: the fold model on its whole training pool.
                surfaces.push((
                    features
                        .validation
                        .as_ref()
                        .map_or(Cow::Borrowed(scoring), |validation| {
                            Cow::Owned(union_rows(scoring, validation))
                        }),
                    PredictionPartition::TrainPool,
                ));
                (estimator, surfaces)
            }
            Phase::Refit => {
                let start = match &task.warm_start_fold {
                    None => None,
                    Some(fold) => Some(self.shared.starts()?.remove(&start_of(task)).ok_or_else(
                        || {
                            DagMlError::RuntimeValidation(format!(
                                "the final fit of `{}` starts from fold `{fold}`, which left no \
                                 weights",
                                task.node_plan.node_id
                            ))
                        },
                    )?),
                };
                let estimator = match self.shared.fold_model(task, fit)? {
                    Some(state) => method.import(&context, &state)?,
                    None => {
                        let layout = &features.layout;
                        method.fit_from(&context, fit, layout, task.into(), start.as_deref())?
                    }
                };
                let one = self.role == N4mRole::Classifier && fit.target_names.len() == 1;
                if let Some(classes) = one.then(|| estimator.classes()).transpose()?.flatten() {
                    self.shared
                        .fitted_classes
                        .lock()
                        .map_err(|_| lock_poisoned("fitted class domain"))?
                        .insert(
                            (
                                task.node_plan.node_id.clone(),
                                task.phase,
                                task.fold_id.clone(),
                            ),
                            classes,
                        );
                }
                let mut surfaces = vec![(Cow::Borrowed(scoring), PredictionPartition::Final)];
                // A REFIT prediction view is an explicitly held-out cohort.
                if let Some(held_out) = &features.test {
                    surfaces.push((Cow::Borrowed(held_out), PredictionPartition::Test));
                }
                (estimator, surfaces)
            }
            Phase::Predict => (
                self.hydrated_estimator(task, &context, method)?,
                vec![(Cow::Borrowed(&features.fit), PredictionPartition::Final)],
            ),
            phase => return Err(unsupported_phase(task, phase)),
        };
        let mut artifacts = Vec::new();
        if task.stores_model() {
            artifacts.push(self.refit_artifact(task, &context, &estimator, method)?);
            artifacts.extend(self.target_artifacts(task, &context, &steps, &target)?);
        }
        let mut scores = Scores::default();
        if matches!(task.phase, Phase::FitCv | Phase::Refit) {
            scores.fit_total_rows = Some(features.fit.sample_ids.len());
            scores.fit_observed_rows = Some(features.fit.y_validity_masks.as_ref().map_or(
                features.fit.sample_ids.len(),
                |masks| {
                    masks
                        .iter()
                        .filter(|row| row.iter().all(|cell| *cell))
                        .count()
                },
            ));
        }
        // A partition can have no row of the group.
        surfaces.retain(|(rows, _)| !group_model || !rows.sample_ids.is_empty());
        for (rows, partition) in surfaces {
            self.score(
                task,
                method,
                &context,
                &estimator,
                &target,
                (rows, &features.fit, &features.layout),
                partition,
                prediction_ports,
                &mut scores,
            )?;
        }
        self.result(task, method, outputs, scores, artifacts)
    }

    /// Predict one surface in the original unit of the target, with its targets and, for
    /// a classifier on a report-only CV surface, its class probabilities. The second port of
    /// a classifier gives them, on every surface, to the final model of a stack.
    #[allow(clippy::too_many_arguments)]
    fn score(
        &self,
        task: &NodeTask,
        method: &NodeMethod,
        context: &Context,
        estimator: &Fitted,
        target: &FittedTarget,
        (mut rows, fit, layout): (Cow<'_, NumericView>, &NumericView, &Layout),
        partition: PredictionPartition,
        prediction_ports: &[String],
        scores: &mut Scores,
    ) -> Result<()> {
        let node_id = &task.node_plan.node_id;
        let names = self
            .shared
            .prediction_names
            .as_ref()
            .unwrap_or(&rows.target_names)
            .clone();
        let predict = |rows: &NumericView| -> Result<Vec<Vec<f64>>> {
            refuse_missing(&method.info, layout, &rows.x)?;
            if self.role == N4mRole::Classifier {
                let labels = estimator.predict_labels(context, rows)?;
                if labels.len() != rows.sample_ids.len() * names.len() {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "the classifier `{node_id}` predicted {} classes for {} rows and {} targets",
                        labels.len(),
                        rows.sample_ids.len(),
                        names.len()
                    )));
                }
                return Ok(labels.chunks(names.len()).map(<[f64]>::to_vec).collect());
            }
            let predicted = estimator.predict(context, rows)?;
            if predicted.cols != names.len() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "native Methods regressor `{node_id}` predicted {} targets for {} target names",
                    predicted.cols,
                    names.len()
                )));
            }
            let mut predicted = target.original_unit(context, predicted)?;
            if let Some(classes) = method.nearest_class {
                let values = predicted.values.iter_mut();
                values.for_each(|value| *value = classes.class(*value));
            }
            Ok(predicted
                .values
                .chunks(predicted.cols)
                .map(<[f64]>::to_vec)
                .collect())
        };
        // A model that also fails on the rows before the test rows is a failed variant.
        let finite = |values: &[Vec<f64>]| values.iter().flatten().all(|value| value.is_finite());
        let sound = scores.predictions.iter().all(|block| finite(&block.values));
        let values = if partition == PredictionPartition::Test && sound {
            let (values, computable) = scores.on_test_rows(task, &rows, fit, |rows| {
                let values = predict(rows)?;
                let text = "the prediction is not a finite number";
                let error = || DagMlError::RuntimeValidation(text.into());
                finite(&values).then_some(values).ok_or_else(error)
            })?;
            rows = computable.map_or(rows, Cow::Owned);
            values
        } else {
            predict(&rows)?
        };
        let fold_id = (task.phase == Phase::FitCv)
            .then(|| task.fold_id.clone())
            .flatten();
        let producer_port = Some(prediction_ports[0].clone());
        let mut stacked = None;
        let targets = rows
            .y
            .as_ref()
            .filter(|_| self.shared.prediction_names.is_none());
        // A replay of labelled rows returns their labels. DAG-ML takes class
        // probabilities from a replay only without labels.
        let several = prediction_ports.len() > 1;
        let scored = !(task.phase == Phase::Predict && targets.is_some());
        // The classes of several targets have no common axis of probabilities.
        let one_target = names.len() == 1;
        let probabilities = (self.role == N4mRole::Classifier && one_target && (scored || several))
            .then(|| estimator.predict_proba(context, &method.info, &rows))
            .transpose()?;
        let given = probabilities.flatten();
        let probabilities = given.as_ref().and_then(|(classes, values)| {
            let classes = classes.as_ref()?;
            is_distribution(classes, values).then_some((classes, values))
        });
        if given.is_some() && probabilities.is_none() && task.phase != Phase::Predict {
            self.shared.note_left_out(task, method)?;
            scores.without_probabilities = true;
            scores.classification_probabilities.clear();
        }
        if let Some((classes, probabilities)) = probabilities {
            let names = classes.iter().map(ToString::to_string).collect();
            let block = ClassificationProbabilityBlock {
                point_is_class_label: true,
                producer_node: node_id.clone(),
                producer_port: producer_port.clone(),
                partition: partition.clone(),
                fold_id: fold_id.clone(),
                sample_ids: rows.sample_ids.clone(),
                class_labels: classes.iter().map(|class| *class as f64).collect(),
                values: probabilities
                    .values
                    .chunks(probabilities.cols)
                    .map(<[f64]>::to_vec)
                    .collect(),
            };
            stacked = (prediction_ports.get(1)).map(|port| (port, names, block.values.clone()));
            scores
                .classification_probabilities
                .extend((scored && !scores.without_probabilities).then_some(block));
        } else if self.role == N4mRole::Classifier && several {
            return Err(DagMlError::RuntimeValidation(format!(
                "`{}` gives no class probabilities, which the stack above it reads",
                method.info.method_id
            )));
        }
        let masks = rows.y_validity_masks.as_deref();
        let unscored = partition == PredictionPartition::Test
            && masks.is_some_and(|masks| !masks.iter().flatten().any(|observed| *observed));
        if unscored {
            // No test row has a value of a target: they have predictions and no score.
        } else if let Some(targets) = targets {
            scores.regression_targets.push(RegressionTargetBlock {
                validity_masks: rows.y_validity_masks.clone(),
                level: PredictionLevel::Sample,
                unit_ids: rows
                    .sample_ids
                    .iter()
                    .cloned()
                    .map(PredictionUnitId::Sample)
                    .collect(),
                values: targets
                    .values
                    .chunks(targets.cols)
                    .map(<[f64]>::to_vec)
                    .collect(),
                target_names: rows.target_names.clone(),
            });
        } else if self.shared.prediction_names.is_none() && task.phase != Phase::Predict {
            return Err(DagMlError::RuntimeValidation(format!(
                "native Methods model `{node_id}` {} requires targets for its {partition:?} rows",
                task.phase.as_str()
            )));
        }
        let block = PredictionBlock {
            prediction_id: Some(format!(
                "n4m:{node_id}:{}:{}:{}:{partition:?}",
                task.phase.as_str(),
                task.variant_id
                    .as_ref()
                    .map(|id| id.as_str())
                    .unwrap_or("base"),
                task.fold_id
                    .as_ref()
                    .map(|id| id.as_str())
                    .unwrap_or("full")
            )),
            producer_node: node_id.clone(),
            producer_port,
            partition,
            fold_id,
            sample_ids: rows.sample_ids.clone(),
            values,
            target_names: names,
        };
        let stacked = stacked.map(|(port, target_names, values)| PredictionBlock {
            prediction_id: block.prediction_id.clone().map(|id| id + ":" + port),
            producer_port: Some(port.clone()),
            values,
            target_names,
            ..block.clone()
        });
        scores.predictions.push(block);
        scores.predictions.extend(stacked);
        Ok(())
    }
}

/// Scored prediction surfaces of one model invocation.
#[derive(Default)]
struct Scores {
    fit_total_rows: Option<usize>,
    fit_observed_rows: Option<usize>,
    predictions: Vec<PredictionBlock>,
    regression_targets: Vec<RegressionTargetBlock>,
    classification_probabilities: Vec<ClassificationProbabilityBlock>,
    /// The model gave no distribution for some rows, so none of its rows keeps one.
    without_probabilities: bool,
    /// Test rows that the node cannot compute, with the reason.
    failed: BTreeMap<SampleId, String>,
}

fn unsupported_phase(task: &NodeTask, phase: Phase) -> DagMlError {
    DagMlError::RuntimeValidation(format!(
        "native Methods estimator node `{}` does not run in {}",
        task.node_plan.node_id,
        phase.as_str()
    ))
}

impl RuntimeController for MethodsEstimatorController {
    fn trial_rng_policy(&self, node: &dag_ml_core::NodePlan) -> RngPolicy {
        // The live catalog contains only native methods. A host operator receives
        // the task seed even when it declares no seed parameter.
        let method = node
            .params
            .get(ESTIMATOR_METHOD_PARAM)
            .and_then(serde_json::Value::as_str)
            .and_then(|id| self.shared.catalog.0.get(id));
        if matches!(self.role, N4mRole::Transformer | N4mRole::Selector)
            && method.is_some_and(|m| {
                m.params
                    .iter()
                    .all(|p| !p.name.ends_with("seed") && p.name != "random_state")
            })
        {
            RngPolicy::IgnoresSeed
        } else {
            node.rng_policy
        }
    }

    fn share_trial_output(
        &self,
        from: (&RunId, &VariantId),
        to: (&RunId, &VariantId),
        outputs: &BTreeMap<String, HandleRef>,
    ) -> Result<()> {
        self.shared.share_trial_output(from, to, outputs)
    }

    fn take_notes(&self) -> Result<Option<serde_json::Value>> {
        RunNote::take()
    }
    fn record_notes(&self, notes: serde_json::Value) -> Result<()> {
        self.shared.record_notes(notes)
    }
    /// Native Methods splitter: one procedure call on the raw split rows with
    /// the declared method inputs; Methods owns the fold arithmetic.
    fn invoke_split(
        &self,
        task: &dag_ml_core::SplitControllerTask,
        provider: &dyn RuntimeDataProvider,
    ) -> Result<dag_ml_core::SplitControllerResult> {
        let method = self.split_method(&task.params)?;
        let refuse = |reason: &str| {
            Err(DagMlError::CampaignValidation(format!(
                "native splitter `{}` {reason}",
                method.method_id
            )))
        };
        let declared = FitDeclarations::parse(&method, &task.params)?;

        // Grouped relations are split by group or not at all.
        // IO can represent independent samples as singleton groups. They
        // impose no extra constraint on a sample-level splitter.
        let codes = task.group_codes.as_deref();
        let grouped = |codes: &&[i64]| codes.iter().collect::<BTreeSet<_>>().len() != codes.len();
        if codes.filter(grouped).is_none()
            && declared.groups.is_none()
            && method.inputs.get("groups").is_some_and(|v| v == "required")
        {
            return refuse(
                "requires groups, and no group of the training rows has two of them: name their \
                 metadata column with `group_by` beside `split`",
            );
        }
        let groups = codes.filter(|codes| method.uses("groups") || grouped(codes));
        let binding = &task.data_binding;
        let request = dag_ml_core::NumericViewRequest {
            node_id: binding.node_id.clone(),
            phase: Phase::Plan,
            variant_id: None,
            fold_id: None,
            binding: binding.clone(),
            identity: Some(task.data_identity.clone()),
            feature_only: false,
            fit_view: dag_ml_core::DataProviderViewSpec {
                sample_ids: Some(task.sample_ids.clone()),
                partition: dag_ml_core::DataRequestPartition::FullTrain,
                fold_id: None,
                source_ids: (!binding.source_ids.is_empty()).then(|| binding.source_ids.clone()),
                columns: None,
                include_augmented: false,
                include_excluded: false,
                branch_view: None,
                extra: BTreeMap::new(),
            },
            prediction_view: None,
        };
        provider.preflight_numeric_view(&request)?;
        let data = provider.numeric_view(&request)?;
        data.validate_for(&request)?;
        let rows = &data.fit;
        // Target-missing samples are never placed in a fold.
        if rows
            .y_validity_masks
            .as_ref()
            .is_some_and(|masks| masks.iter().any(|row| row.contains(&false)))
        {
            return refuse("received target-missing samples; declare their fold set instead");
        }
        let one_row = !method.uses("groups");
        if !one_row && task.params.contains_key(dag_ml_core::GROUP_VALUES_PARAM) {
            return refuse(
                "reads the groups and every row itself: remove `group_features` and `group_target`",
            );
        }
        let values = GroupValues::of(&task.params)?;
        if values.target == Some(GroupValue::Mean) && self.shared.learns_classes()? {
            return refuse(
                "cannot read the mean of classes: write `mode` or `first` in `group_target`",
            );
        }
        let shared_out = groups.filter(|_| one_row).map(|codes| {
            let classes = self.shared.learns_classes()?;
            Ok::<_, DagMlError>(GroupRows::of(rows, codes, classes, values))
        });
        let shared_out = shared_out.transpose()?;
        let groups = groups.filter(|_| shared_out.is_none());
        let rows = shared_out.as_ref().map_or(rows, |groups| &groups.rows);
        let answer = |folds: Vec<dag_ml_core::SplitFoldIndices>| {
            let folds = match &shared_out {
                Some(groups) => groups.folds(folds)?,
                None => folds,
            };
            Ok(dag_ml_core::SplitControllerResult {
                schema: dag_ml_core::SPLIT_CONTROLLER_RESULT_SCHEMA.to_string(),
                folds,
            })
        };
        let scope = HostTask {
            node_id: task.split_id.clone(),
            phase: Phase::Plan.as_str().into(),
            role: Some(N4mRole::Splitter.as_str()),
            ..HostTask::default()
        };
        let layout = self.shared.layout(binding, rows)?;
        let context = Context::new().map_err(|e| native_error("context_create", e))?;
        let (rows, layout) = &self.before_split(task, &context, rows, layout)?;
        if method.inputs.get("x").is_none_or(|needed| needed != "none") {
            source_forms::refuse_forms(
                &binding.node_id,
                layout,
                "can choose the folds from the features",
            )?;
        }
        if let Some(host) = HostNode::new(&method, &task.params, scope)? {
            return answer(host.split(layout.host_rows(&method, &declared, rows, groups)?)?);
        }
        let mut params = task.params.clone();
        params.remove(ESTIMATOR_METHOD_PARAM);
        params.remove(SPLIT_STEPS_PARAM);
        params.remove(dag_ml_core::GROUP_VALUES_PARAM);
        params.remove(METHODS_ESTIMATOR_FIT_INPUTS_PARAM);
        let params = method.procedure_params(&context, &params)?;
        let folds = layout.invoke(
            &method,
            &declared,
            rows,
            projection::Scope {
                node_id: &task.split_id,
                phase: Phase::Plan,
                fold_id: None,
                params: &task.params,
                units: false,
            },
            groups,
            |inputs| {
                operator_clock(|| {
                    roles::run_procedure(&context, &method.method_id, Some(&params), inputs)
                })
                .and_then(|result| result.folds())
                .map_err(|error| {
                    // Methods names its procedure, and not the setting that it refuses.
                    let params = task.params.iter();
                    let params = params.filter(|(name, _)| *name != ESTIMATOR_METHOD_PARAM);
                    let params = params.map(|(name, value)| format!("`{name}` = {value}"));
                    DagMlError::RuntimeValidation(format!(
                        "the splitter `{}` makes no folds of {} rows with {}. Each fold needs \
                         training rows and validation rows, so a share as `test_size` lies between \
                         0 and 1, without both ends ({error})",
                        method.method_id,
                        rows.sample_ids.len(),
                        Vec::from_iter(params).join(", "),
                    ))
                })
            },
        )?;
        let indices = |values: Vec<i64>| -> Result<Vec<usize>> {
            values
                .into_iter()
                .map(|value| {
                    usize::try_from(value).map_err(|_| {
                        DagMlError::CampaignValidation(format!(
                            "native splitter returned invalid index {value}"
                        ))
                    })
                })
                .collect()
        };
        let folds = folds.into_iter().map(|fold| {
            Ok(dag_ml_core::SplitFoldIndices {
                train: indices(fold.train)?,
                validation: indices(fold.test)?,
            })
        });
        answer(folds.collect::<Result<_>>()?)
    }

    fn retain_run_resources(
        &self,
        run_id: &RunId,
        variant_id: Option<&VariantId>,
    ) -> Result<Option<Arc<dyn std::fmt::Debug + Send + Sync>>> {
        retain_feature_store(&self.shared, run_id, variant_id)
    }

    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        Err(DagMlError::RuntimeValidation(format!(
            "native Methods estimator node `{}` requires a RuntimeDataProvider numeric view",
            task.node_plan.node_id
        )))
    }

    fn invoke_with_data_provider(
        &self,
        task: &NodeTask,
        provider: &dyn RuntimeDataProvider,
    ) -> Result<NodeResult> {
        // Retain the original direct-call contract. Scheduler invocations use
        // the graph's declared ports through the hook below.
        self.invoke_with_data_provider_and_prediction_ports(task, provider, &["oof".into()])
    }

    fn invoke_with_data_provider_and_prediction_ports(
        &self,
        task: &NodeTask,
        provider: &dyn RuntimeDataProvider,
        prediction_ports: &[String],
    ) -> Result<NodeResult> {
        if self.role == N4mRole::Classifier && matches!(task.phase, Phase::FitCv | Phase::Refit) {
            self.shared
                .fitted_classes
                .lock()
                .map_err(|_| lock_poisoned("fitted class domain"))?
                .remove(&(
                    task.node_plan.node_id.clone(),
                    task.phase,
                    task.fold_id.clone(),
                ));
        }
        if Some(&task.node_plan.kind) != self.kind.as_ref() {
            return Err(DagMlError::RuntimeValidation(format!(
                "native Methods {} controller cannot serve {:?} node `{}`",
                self.role.as_str(),
                task.node_plan.kind,
                task.node_plan.node_id
            )));
        }
        if matches!(self.role, N4mRole::Regressor | N4mRole::Classifier)
            && (prediction_ports.is_empty()
                || prediction_ports.len() > 1 + usize::from(self.role == N4mRole::Classifier)
                || prediction_ports.iter().any(|port| port.trim().is_empty()))
        {
            return Err(DagMlError::RuntimeValidation(format!(
                "native Methods model `{}` requires exactly one prediction output port, or for a classifier a second one with its class probabilities, got {:?}",
                task.node_plan.node_id, prediction_ports
            )));
        }
        if self.role != N4mRole::Regressor {
            super::residual::refuse_residual_targets(task)?;
        }
        OPERATOR_NS.with(|clock| clock.set(0));
        if self.role == N4mRole::Augmenter {
            let features = self.input_features(task, provider)?;
            let mut result = self.augment(task, &features)?;
            self.terminal_procedures(task, &mut result)?;
            result.operator_elapsed_ns = Some(OPERATOR_NS.with(Cell::get));
            return Ok(result);
        }
        let method = NodeMethod::from_task(task, self.role, &self.shared.catalog)?;
        if self.kind == Some(dag_ml_core::NodeKind::YTransform) {
            return self.target_step(task, method);
        }
        let features = self.input_features(task, provider)?;
        if features.mixed_targets
            && method.filters().any(|method| {
                method.declared.sample_weight.is_some()
                    || method.declared.external_parameter.is_some()
                    || method.declared.groups.is_some()
                    || method.declared.fold_ids.is_some()
                    || method.declared.target_domain.is_some()
            })
        {
            return Err(DagMlError::RuntimeValidation(
                "mixed-parent operands need an explicit inheritance policy".into(),
            ));
        }
        if !matches!(self.role, N4mRole::Transformer | N4mRole::Selector) {
            method.reads(&task.node_plan.node_id, &features.layout)?;
        }
        let result = match self.role {
            N4mRole::Transformer | N4mRole::Selector => self.transform(task, &method, &features),
            N4mRole::Regressor | N4mRole::Classifier => {
                self.shared.note_input(task, &features);
                self.model(task, &method, &features, prediction_ports)
            }
            N4mRole::SampleFilter if self.kind == Some(dag_ml_core::NodeKind::Tag) => {
                self.tag(task, &method, &features)
            }
            N4mRole::SampleFilter => self.sample_filter(task, &method, &features),
            role => Err(DagMlError::RuntimeValidation(format!(
                "native Methods {} role has no native execution path",
                role.as_str()
            ))),
        };
        if result.is_err()
            && self.role == N4mRole::Classifier
            && matches!(task.phase, Phase::FitCv | Phase::Refit)
        {
            self.shared
                .fitted_classes
                .lock()
                .map_err(|_| lock_poisoned("fitted class domain"))?
                .remove(&(
                    task.node_plan.node_id.clone(),
                    task.phase,
                    task.fold_id.clone(),
                ));
        }
        let mut result = result?;
        self.terminal_procedures(task, &mut result)?;
        result.operator_elapsed_ns = Some(OPERATOR_NS.with(Cell::get));
        Ok(result)
    }

    fn take_fitted_class_domain(
        &self,
        node_id: &dag_ml_core::NodeId,
        phase: Phase,
        fold_id: Option<&dag_ml_core::FoldId>,
    ) -> Result<Option<Vec<i64>>> {
        if self.role != N4mRole::Classifier {
            return Ok(None);
        }
        Ok(self
            .shared
            .fitted_classes
            .lock()
            .map_err(|_| lock_poisoned("fitted class domain"))?
            .remove(&(node_id.clone(), phase, fold_id.cloned())))
    }

    fn export_artifact_payload(&self, artifact_id: &ArtifactId) -> Result<Option<StateBytes>> {
        Ok(self
            .shared
            .exported
            .lock()
            .map_err(|_| lock_poisoned("N4ME export"))?
            .remove(artifact_id))
    }

    fn refit_selected_feature_indices(&self, payload: &[u8]) -> Result<Option<Vec<i64>>> {
        if self.role != N4mRole::Selector {
            return Ok(None);
        }
        let context = Context::new().map_err(|error| native_error("context_create", error))?;
        let estimator = Estimator::from_n4me(&context, payload)
            .map_err(|error| native_error("import_n4me", error))?;
        let capabilities = estimator
            .capabilities()
            .map_err(|error| native_error("capabilities", error))?;
        (capabilities & roles::CAP_SELECTED_INDICES != 0)
            .then(|| {
                estimator
                    .selected_indices()
                    .map_err(|error| native_error("selected_indices", error))
            })
            .transpose()
    }

    fn requires_refit_target(&self, node: &dag_ml_core::NodePlan) -> Result<bool> {
        if self.role == N4mRole::Augmenter {
            return Ok(false);
        }
        // Archives of saved models are checked here too.
        let method =
            NodeMethod::from_params(&node.params, &node.node_id, self.role, &self.shared.catalog)?;
        // A host transform receives the target when there is one, as in the folds.
        let hosted = method.info.kind.as_deref() == Some(HOST_METHOD_KIND);
        let supervised = method.filters().any(NodeMethod::supervised);
        Ok(supervised || (hosted && method.info.uses("y")))
    }

    fn hydrate_artifact_payload(
        &self,
        request: &ArtifactMaterializationRequest,
        payload: &StateBytes,
    ) -> Result<HandleRef> {
        let artifact = &request.artifact;
        let native = artifact.kind == NATIVE_ESTIMATOR_ARTIFACT_KIND;
        if native {
            self.runtime.ensure_n4me_compatible(artifact)?;
        }
        if !is_estimator_artifact(artifact)
            || artifact.backend != Some(ArtifactBackend::Raw)
            || artifact.controller_id != self.id
            || request.controller_id != self.id
        {
            return Err(DagMlError::RuntimeValidation(format!(
                "native Methods {} controller cannot hydrate artifact `{}`",
                self.role.as_str(),
                artifact.id
            )));
        }
        if artifact.content_fingerprint.as_deref() != Some(payload.sha256())
            || artifact.size_bytes != Some(payload.len() as u64)
        {
            return Err(DagMlError::RuntimeValidation(format!(
                "N4ME payload `{}` does not match its artifact reference",
                artifact.id
            )));
        }
        let inspect = || inspect_estimator_artifact(&self.shared.catalog, artifact, payload);
        if artifact.native_estimator_descriptor != native.then(inspect).transpose()? {
            return Err(DagMlError::RuntimeValidation(format!(
                "N4ME payload `{}` does not match its inspected estimator descriptor",
                artifact.id
            )));
        }
        let handle = self.handle(HandleKind::Model);
        self.shared
            .hydrated
            .lock()
            .map_err(|_| lock_poisoned("hydrated N4ME"))?
            .insert(handle.handle, payload.clone());
        Ok(handle)
    }

    fn release_hydrated_artifact_payload(&self, handle: &HandleRef) -> Result<()> {
        if handle.kind != HandleKind::Model || handle.owner_controller != self.id {
            return Err(DagMlError::RuntimeValidation(format!(
                "native Methods {} controller cannot release foreign handle {}",
                self.role.as_str(),
                handle.handle
            )));
        }
        // PREDICT consumes its entry; rollback reaches this hook too, so an
        // absent entry is not an ownership failure.
        self.shared
            .hydrated
            .lock()
            .map_err(|_| lock_poisoned("hydrated N4ME"))?
            .remove(&handle.handle);
        Ok(())
    }
}

#[path = "operation.rs"]
mod operation;
pub(crate) use one_fit::FINAL_MODEL_OF_FOLD;
pub use operation::FeatureStore;

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::AtomicU64;

    use serde_json::{json, Value};

    use super::*;
    use dag_ml_core::bundle::{build_execution_bundle, ReplayPhaseRequest};
    use dag_ml_core::controller_adapter::derive_host_controller_registry;
    use dag_ml_core::data::{DataBinding, ExternalDataPlanEnvelope};
    use dag_ml_core::graph::GraphSpec;
    use dag_ml_core::plan::{build_execution_plan, CampaignSpec, ExecutionPlan};
    use dag_ml_core::runtime::{
        BundleReplayExecution, DataMaterializationRequest, DataViewRequest, InMemoryArtifactStore,
        NumericViewData, NumericViewRequest, RunContext, RuntimeArtifactStore, SequentialScheduler,
    };
    use dag_ml_core::training::TrainingDataIdentity;
    use dag_ml_core::{BundleId, FoldId, FoldPartitionMode, NodeId, RunId, SampleId};

    const ENVELOPE: &str = include_str!(
        "../../../tests/fixtures/methods/package/data/coordinator_data_plan_envelope_sample12.json"
    );
    const SOURCE: &str = "exclude:outlier";

    #[test]
    fn only_a_refusal_of_the_method_is_an_operator_failure() {
        use n4m::ErrorKind::*;
        let code = |kind| {
            let message = "n_components upper bound is 7; got 8".to_string();
            let error = n4m::Error {
                kind,
                status: 1,
                message,
            };
            operator_error("fit", error).code().to_string()
        };
        for kind in [
            InvalidArgument,
            ShapeMismatch,
            NumericalFailure,
            ConvergenceFailed,
        ] {
            assert_eq!(code(kind), "operator_failure", "{kind:?}");
        }
        for kind in [
            OutOfMemory,
            Cancelled,
            AbiMismatch,
            BackendUnavailable,
            Internal,
        ] {
            assert_eq!(code(kind), "runtime_validation", "{kind:?}");
        }
    }

    #[test]
    fn feature_leases_release_variants_before_the_retained_scope_drops() {
        let shared = Arc::new(SharedState {
            children: Vec::new(),
            prediction_names: None,
            operands: RwLock::default(),
            catalog: NativeCatalog(BTreeMap::new()),
            next_handle: AtomicU64::default(),
            features: Mutex::default(),
            starts: Mutex::default(),
            only_fold: OnceLock::new(),
            held_out: OnceLock::new(),
            shown: OnceLock::new(),
            exported: Mutex::default(),
            hydrated: Mutex::default(),
            kept: OnceLock::new(),
            fitted_classes: Mutex::default(),
            row_branches: None,
            augmentations: Vec::new(),
            row_labels: RwLock::default(),
            node_sources: NodeSources::default(),
            borrowed_fits: Mutex::default(),
            left_out: Mutex::default(),
            components: Mutex::default(),
        });
        let first_run = RunId::new("run:first").unwrap();
        let second_run = RunId::new("run:second").unwrap();
        let make_features = || {
            Arc::new(FeatureSet {
                layout: Layout::default(),
                fit: NumericView {
                    y_validity_masks: None,
                    sample_ids: vec![SampleId::new("a").unwrap()],
                    x: NumericMatrix {
                        values: vec![1.0],
                        rows: 1,
                        cols: 1,
                    },
                    y: None,
                    target_names: vec![],
                },
                validation: None,
                test: None,
                fit_scoring: None,
                mixed_targets: false,
                rows: RowUse::Every,
            })
        };
        let retained = VariantId::new("variant:retained").unwrap();
        let owner = ControllerId::new("controller:test").unwrap();
        let acquire = |run_id: &RunId, variant_id: Option<&VariantId>, id| {
            let lease = retain_feature_store(&shared, run_id, variant_id)
                .unwrap()
                .unwrap();
            let handle = HandleRef {
                handle: id,
                owner_controller: owner.clone(),
                kind: HandleKind::Data,
            };
            let scope = FeatureScope {
                run_id: run_id.clone(),
                variant_id: variant_id.cloned(),
            };
            let features = make_features();
            let buffer = Arc::downgrade(&features);
            shared
                .features
                .lock()
                .unwrap()
                .get_mut(&scope)
                .unwrap()
                .handles
                .insert(id, (owner.clone(), features));
            (lease, scope, handle, buffer)
        };

        let (lease, scope, handle, retained_buffer) = acquire(&first_run, Some(&retained), 1);
        let clone = lease.clone();
        let same_scope = retain_feature_store(&shared, &first_run, Some(&retained))
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(&lease, &same_scope));
        let (other_run, other_scope, _, _) = acquire(&second_run, Some(&retained), 2);
        let (no_variant, no_variant_scope, _, _) = acquire(&first_run, None, 3);

        for index in 4..100 {
            let variant = VariantId::new(format!("variant:candidate-{index}")).unwrap();
            let (candidate, candidate_scope, candidate_handle, candidate_buffer) =
                acquire(&first_run, Some(&variant), index);
            {
                let store = shared.features.lock().unwrap();
                assert!(store[&scope].get(&handle).is_some());
                assert!(store[&candidate_scope].get(&candidate_handle).is_some());
                assert!(store[&candidate_scope].get(&handle).is_none());
                assert!(store[&scope].get(&candidate_handle).is_none());
            }
            drop(candidate);
            assert!(candidate_buffer.upgrade().is_none());
            assert!(retained_buffer.upgrade().is_some());
            let store = shared.features.lock().unwrap();
            assert!(!store.contains_key(&candidate_scope));
            assert_eq!(store.len(), 3);
        }

        let trial = VariantId::new("variant:trial").unwrap();
        let next = retain_feature_store(&shared, &second_run, Some(&trial)).unwrap();
        shared
            .share_trial_output(
                (&first_run, &retained),
                (&second_run, &trial),
                &BTreeMap::from([("x".into(), handle)]),
            )
            .unwrap();
        drop(lease);
        drop(clone);
        assert!(shared.features.lock().unwrap().contains_key(&scope));
        drop(same_scope);
        assert!(retained_buffer.upgrade().is_some());
        drop(next);
        assert!(retained_buffer.upgrade().is_none());
        {
            let store = shared.features.lock().unwrap();
            assert!(!store.contains_key(&scope));
            assert!(store.contains_key(&other_scope));
            assert!(store.contains_key(&no_variant_scope));
        }
        drop(no_variant);
        drop(other_run);
        assert!(shared.features.lock().unwrap().is_empty());
    }

    fn runtime() -> MethodsRuntime {
        crate::native_methods_replay::configure_methods_runtime_for_source(std::path::Path::new(
            &std::env::var_os("NIRS4ALL_METHODS_LIB").unwrap(),
        ))
        .unwrap()
    }

    /// Shared N4ME fixture written by the n4m Python binding.
    fn fixture() -> Value {
        let path = std::env::var_os("N4M_ESTIMATOR_ROLES_FIXTURE")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
                    "../../../../../nirs4all-methods/parity/fixtures/estimator_roles_n4me.json",
                )
            });
        serde_json::from_str(&std::fs::read_to_string(path).expect("n4m roles fixture")).unwrap()
    }

    fn rows(value: &Value) -> Vec<Vec<f64>> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|row| match row.as_array() {
                Some(row) => row.iter().map(|v| v.as_f64().unwrap()).collect(),
                None => vec![row.as_f64().unwrap()],
            })
            .collect()
    }

    fn base64(text: &str) -> Vec<u8> {
        let value = |byte: u8| match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => panic!("invalid base64"),
        };
        let digits = text.bytes().filter(|byte| *byte != b'=').map(value);
        let (mut out, mut buffer, mut bits) = (Vec::new(), 0u32, 0);
        for digit in digits {
            buffer = (buffer << 6) | u32::from(digit);
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                out.push((buffer >> bits) as u8);
            }
        }
        out
    }

    fn close(actual: &[f64], expected: &[f64], tolerance: f64, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length");
        for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tolerance * (1.0 + e.abs()),
                "{label}[{index}]: {a} vs {e}"
            );
        }
    }

    fn sample(prefix: &str, index: usize) -> SampleId {
        SampleId::new(format!("sample:{prefix}{index:02}")).unwrap()
    }

    /// Provider-owned numeric rows keyed by sample identity.
    struct Provider {
        train: BTreeMap<SampleId, (Vec<f64>, f64)>,
        predict: Vec<(SampleId, Vec<f64>)>,
        /// Labels of the rows to predict, when their record has them.
        predict_y: Option<Vec<f64>>,
        next: AtomicU64,
        refit_envelope: Option<ExternalDataPlanEnvelope>,
        /// Serve fit rows in reverse view order (a misbehaving provider).
        reverse_fit: std::sync::atomic::AtomicBool,
        /// Samples whose stored target is a masked placeholder.
        masked: BTreeSet<SampleId>,
    }

    impl Provider {
        fn new(x: &[Vec<f64>], y: &[f64], x_predict: &[Vec<f64>]) -> Self {
            Self {
                train: x
                    .iter()
                    .zip(y)
                    .enumerate()
                    .map(|(index, (row, y))| (sample("", index), (row.clone(), *y)))
                    .collect(),
                predict: x_predict
                    .iter()
                    .enumerate()
                    .map(|(index, row)| (sample("p", index), row.clone()))
                    .collect(),
                predict_y: None,
                next: AtomicU64::new(0),
                refit_envelope: None,
                reverse_fit: std::sync::atomic::AtomicBool::new(false),
                masked: BTreeSet::new(),
            }
        }

        fn handle(&self, kind: HandleKind) -> HandleRef {
            HandleRef {
                handle: self.next.fetch_add(1, Ordering::SeqCst) + 1,
                kind,
                owner_controller: ControllerId::new("controller:data.provider").unwrap(),
            }
        }

        fn dataset(&self, ids: &[SampleId]) -> NumericView {
            let rows = ids.iter().map(|id| &self.train[id]).collect::<Vec<_>>();
            NumericView {
                y_validity_masks: ids.iter().any(|id| self.masked.contains(id)).then(|| {
                    ids.iter()
                        .map(|id| vec![!self.masked.contains(id)])
                        .collect()
                }),
                sample_ids: ids.to_vec(),
                x: NumericMatrix {
                    values: rows.iter().flat_map(|(x, _)| x.iter().copied()).collect(),
                    rows: rows.len(),
                    cols: rows[0].0.len(),
                },
                y: Some(NumericMatrix {
                    values: rows.iter().map(|(_, y)| *y).collect(),
                    rows: rows.len(),
                    cols: 1,
                }),
                target_names: vec!["y".to_string()],
            }
        }
    }

    impl RuntimeDataProvider for Provider {
        fn materialize(&self, _request: &DataMaterializationRequest) -> Result<HandleRef> {
            Ok(self.handle(HandleKind::Data))
        }

        fn make_view(&self, _request: &DataViewRequest) -> Result<HandleRef> {
            Ok(self.handle(HandleKind::DataView))
        }

        fn training_data_identity(
            &self,
            binding: &DataBinding,
        ) -> Result<Option<TrainingDataIdentity>> {
            if let Some(envelope) = &self.refit_envelope {
                return envelope
                    .target_content_fingerprint
                    .as_ref()
                    .map(|_| TrainingDataIdentity::from_binding_envelope(binding, envelope))
                    .transpose();
            }
            let mut identity = TrainingDataIdentity {
                requirement_key: dag_ml_core::data::data_binding_requirement_key(
                    &binding.node_id,
                    &binding.input_name,
                ),
                schema_fingerprint: "a".repeat(64),
                plan_fingerprint: "b".repeat(64),
                relation_fingerprint: "c".repeat(64),
                data_content_fingerprint: "d".repeat(64),
                target_content_fingerprint: "e".repeat(64),
                identity_fingerprint: String::new(),
            };
            identity.identity_fingerprint = identity.compute_fingerprint()?;
            Ok(Some(identity))
        }

        fn coordinator_relations(
            &self,
            _binding: &DataBinding,
        ) -> Result<Option<dag_ml_core::SampleRelationSet>> {
            Ok(self
                .refit_envelope
                .as_ref()
                .and_then(|envelope| envelope.coordinator_relations.clone()))
        }

        fn refit_sample_ids(&self, _binding: &DataBinding) -> Result<Option<Vec<SampleId>>> {
            Ok(self
                .refit_envelope
                .as_ref()
                .map(|_| self.train.keys().cloned().collect()))
        }

        fn numeric_view_capability(&self) -> Result<()> {
            Ok(())
        }

        fn numeric_view(&self, request: &NumericViewRequest) -> Result<NumericViewData> {
            if request.phase == Phase::Predict {
                return Ok(NumericViewData {
                    fit: NumericView {
                        y_validity_masks: None,
                        sample_ids: self.predict.iter().map(|(id, _)| id.clone()).collect(),
                        x: NumericMatrix {
                            values: self.predict.iter().flat_map(|(_, x)| x.clone()).collect(),
                            rows: self.predict.len(),
                            cols: self.predict[0].1.len(),
                        },
                        y: self.predict_y.as_ref().map(|y| NumericMatrix {
                            values: y.clone(),
                            rows: y.len(),
                            cols: 1,
                        }),
                        target_names: vec!["y".to_string()],
                    },
                    prediction: None,
                });
            }
            let mut fit_ids = request.fit_view.sample_ids.clone().unwrap();
            if self.reverse_fit.load(Ordering::SeqCst) {
                fit_ids.reverse();
            }
            let mut fit = self.dataset(&fit_ids);
            if self
                .refit_envelope
                .as_ref()
                .is_some_and(|envelope| envelope.target_content_fingerprint.is_none())
            {
                fit.y = None;
                fit.target_names.clear();
            }
            Ok(NumericViewData {
                fit,
                prediction: request
                    .prediction_view
                    .as_ref()
                    .map(|view| self.dataset(view.sample_ids.as_ref().unwrap())),
            })
        }
    }

    /// Replay store hydrating raw payloads through their owning controller.
    struct HydratingStore<'a> {
        controllers: &'a RuntimeControllerRegistry,
        payloads: &'a BTreeMap<ArtifactId, StateBytes>,
    }

    impl RuntimeArtifactStore for HydratingStore<'_> {
        fn materialize(&self, request: &ArtifactMaterializationRequest) -> Result<HandleRef> {
            self.controllers
                .get(&request.controller_id)
                .unwrap()
                .hydrate_artifact_payload(request, &self.payloads[&request.artifact.id])
        }
    }

    fn envelope() -> ExternalDataPlanEnvelope {
        serde_json::from_str(ENVELOPE).unwrap()
    }

    fn node(id: &str, kind: &str, method_id: &str, params: Value, output: Value) -> Value {
        let mut all = json!({"method_id": method_id});
        all.as_object_mut()
            .unwrap()
            .extend(params.as_object().unwrap().clone());
        json!({
            "id": id, "kind": kind, "operator": format!("n4m:{method_id}"), "params": all,
            "ports": {
                "inputs": [{"name": "x", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": ""}],
                "outputs": [output]
            },
            "metadata": {}, "seed_label": null
        })
    }

    fn data_edge(source: &str, target: &str) -> Value {
        json!({
            "source": {"node_id": source, "port_name": "x_out"},
            "target": {"node_id": target, "port_name": "x"},
            "contract": {"kind": "data", "representation": "tabular_numeric", "requires_oof": false, "requires_fold_alignment": true, "propagates_lineage": true}
        })
    }

    /// Plan of `nodes` resolved through the controllers derived from the live
    /// n4m manifest; the first node reads the attested data binding.
    fn plan(nodes: Vec<Value>, edges: Vec<Value>, folds: usize, n_samples: usize) -> ExecutionPlan {
        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let source = nodes[0]["id"].as_str().unwrap().to_string();
        let graph: GraphSpec = serde_json::from_value(json!({
            "id": "graph:n4m.roles", "interface": {"inputs": [], "outputs": []},
            "nodes": nodes, "edges": edges, "search_space_fingerprint": null, "metadata": {}
        }))
        .unwrap();
        let envelope = envelope();
        let binding = json!({
            "node_id": source, "input_name": "x", "request_id": "nir-to-tabular",
            "schema_fingerprint": envelope.schema_fingerprint,
            "plan_fingerprint": envelope.plan_fingerprint,
            "relation_fingerprint": envelope.relation_fingerprint,
            "output_representation": "tabular_numeric", "feature_set_id": "x",
            "source_ids": ["nir"], "require_relations": false
        });
        let ids = (0..n_samples)
            .map(|index| sample("", index))
            .collect::<Vec<_>>();
        let fold_size = n_samples / folds;
        let fold_set = json!({
            "id": "outer",
            "sample_ids": ids,
            "folds": (0..folds).map(|fold| {
                let (validation, train): (Vec<_>, Vec<_>) = ids
                    .iter()
                    .enumerate()
                    .partition(|(index, _)| index / fold_size == fold);
                json!({
                    "fold_id": format!("fold:{fold}"),
                    "train_sample_ids": train.into_iter().map(|(_, id)| id).collect::<Vec<_>>(),
                    "validation_sample_ids": validation.into_iter().map(|(_, id)| id).collect::<Vec<_>>(),
                    "metadata": {}
                })
            }).collect::<Vec<_>>(),
            "sample_groups": {}
        });
        let campaign: CampaignSpec = serde_json::from_value(json!({
            "id": "campaign:n4m.roles", "root_seed": 7,
            "split_invocation": {"id": "split:outer", "controller_id": null, "params": {}, "fold_set": fold_set},
            "data_bindings": {source: [binding]}
        }))
        .unwrap();
        build_execution_plan("plan:n4m.roles", graph, campaign, &registry).unwrap()
    }

    fn controllers() -> RuntimeControllerRegistry {
        let mut registry = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut registry, runtime()).unwrap();
        registry
    }

    fn snv_cppls() -> (Vec<Value>, Vec<Value>) {
        let data = json!({"name": "x_out", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": ""});
        let prediction = json!({"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""});
        (
            vec![
                node(
                    SOURCE,
                    "transform",
                    "preprocessing.scatter.snv",
                    json!({}),
                    data,
                ),
                node(
                    "model:cppls",
                    "model",
                    "models.pls.cppls",
                    json!({"n_components": 3}),
                    prediction,
                ),
            ],
            vec![data_edge(SOURCE, "model:cppls")],
        )
    }

    /// One resampled holdout fold over the last quarter of the rows; REFIT
    /// fits on its training rows only.
    fn holdout_plan(n: usize) -> ExecutionPlan {
        let (nodes, edges) = snv_cppls();
        let base = plan(nodes, edges, 2, n);
        let ids = (0..n).map(|i| sample("", i)).collect::<Vec<_>>();
        let cut = n - n / 4;
        let mut campaign = base.campaign.clone();
        let split = campaign.split_invocation.as_mut().unwrap();
        split.fold_set = Some(
            serde_json::from_value(json!({
                "id": "holdout", "sample_ids": ids, "partition_mode": "resampled",
                "folds": [{
                    "fold_id": "fold:holdout", "train_sample_ids": ids[..cut],
                    "validation_sample_ids": ids[cut..], "metadata": {}
                }],
                "sample_groups": {}
            }))
            .unwrap(),
        );
        split.refit_scope = dag_ml_core::plan::RefitScope::HoldoutTrain;
        build_execution_plan(
            "plan:n4m.holdout",
            base.graph_plan.graph.clone(),
            campaign,
            &methods_estimator_controller_registry(&runtime()).unwrap(),
        )
        .unwrap()
    }

    struct HoldoutRun {
        cv: RunContext,
        refit: RunContext,
        refit_results: Vec<NodeResult>,
        payloads: BTreeMap<String, StateBytes>,
    }

    fn run_fit_cv_and_refit(plan: &ExecutionPlan, provider: &Provider) -> HoldoutRun {
        let controllers = controllers();
        let mut cv = RunContext::new(RunId::new("run:n4m.holdout").unwrap(), Some(7));
        cv.variant_id = Some(plan.variants[0].variant_id.clone());
        SequentialScheduler
            .execute_campaign_phase_with_data_provider(
                plan,
                &controllers,
                provider,
                &mut cv,
                Phase::FitCv,
            )
            .unwrap();
        let mut store = InMemoryArtifactStore::new();
        let mut refit = RunContext::new(RunId::new("run:n4m.holdout.refit").unwrap(), Some(7));
        refit.variant_id = Some(plan.variants[0].variant_id.clone());
        let refit_results = SequentialScheduler
            .execute_campaign_phase_with_data_provider_and_artifact_store(
                plan,
                &controllers,
                provider,
                &mut store,
                &mut refit,
                Phase::Refit,
            )
            .unwrap();
        let payloads = store
            .refit_artifacts()
            .iter()
            .map(|record| {
                let payload = controllers
                    .get(&record.controller_id)
                    .unwrap()
                    .export_artifact_payload(&record.artifact.id)
                    .unwrap()
                    .unwrap();
                (record.node_id.to_string(), payload)
            })
            .collect();
        HoldoutRun {
            cv,
            refit,
            refit_results,
            payloads,
        }
    }

    /// `base` with one resampled holdout fold training on `train` (in that
    /// order) and validating on the other rows, refitted on `train` only.
    fn with_holdout(base: &ExecutionPlan, train: &[SampleId]) -> ExecutionPlan {
        let ids = base.fold_set.as_ref().unwrap().sample_ids.clone();
        let validation = ids
            .iter()
            .filter(|id| !train.contains(id))
            .collect::<Vec<_>>();
        let mut campaign = base.campaign.clone();
        let split = campaign.split_invocation.as_mut().unwrap();
        split.fold_set = Some(
            serde_json::from_value(json!({
                "id": "holdout", "sample_ids": ids, "partition_mode": "resampled",
                "folds": [{"fold_id": "fold:holdout", "train_sample_ids": train,
                           "validation_sample_ids": validation, "metadata": {}}],
                "sample_groups": {}
            }))
            .unwrap(),
        );
        split.refit_scope = dag_ml_core::plan::RefitScope::HoldoutTrain;
        build_execution_plan(
            "plan:n4m.holdout.ordered",
            base.graph_plan.graph.clone(),
            campaign,
            &methods_estimator_controller_registry(&runtime()).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn holdout_refit_fits_the_holdout_training_rows_in_fold_order() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let y = rows(&fixture["y_train"]).concat();
        let n = x.len();
        let provider = Provider::new(&x, &y, &rows(&fixture["x_test"]));
        // A splitter may return training rows out of sample order (Kennard-Stone).
        let mut train = (0..n - n / 4).map(|i| sample("", i)).collect::<Vec<_>>();
        train.reverse();
        train.swap(1, 4);
        let plan = with_holdout(
            &step_plan(noise(11), Some(("train_only", "none")), 7, n),
            &train,
        );
        let run = run_fit_cv_and_refit(&plan, &provider);
        let refit_final = block(
            run.refit.prediction_store.blocks(),
            PredictionPartition::Final,
            None,
        );
        assert_eq!(refit_final.sample_ids, train);
        // Same rows, same order, same node seed: the REFIT model is the
        // scored holdout-fold model, so its in-sample predictions match bit for bit.
        let fold_train = block(
            run.cv.prediction_store.blocks(),
            PredictionPartition::Train,
            Some("fold:holdout"),
        );
        assert_eq!(fold_train.sample_ids, train);
        assert_eq!(refit_final.values, fold_train.values);
    }

    #[test]
    fn holdout_refit_scope_never_fits_holdout_rows_and_ignores_their_values() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let y = rows(&fixture["y_train"]).concat();
        let predict = rows(&fixture["x_test"]);
        let plan = holdout_plan(x.len());
        let fold = &plan.fold_set.as_ref().unwrap().folds[0];
        let holdout = fold.validation_sample_ids.iter().collect::<BTreeSet<_>>();
        let first = run_fit_cv_and_refit(&plan, &Provider::new(&x, &y, &predict));

        // REFIT fits and scores the holdout fold's training rows only.
        let refit_final = block(
            first.refit.prediction_store.blocks(),
            PredictionPartition::Final,
            None,
        );
        assert_eq!(refit_final.sample_ids, fold.train_sample_ids);
        for result in &first.refit_results {
            assert!(result
                .predictions
                .iter()
                .all(|block| block.sample_ids.iter().all(|id| !holdout.contains(id))));
        }
        let direct = Direct::fit(
            &x[..fold.train_sample_ids.len()],
            &y[..fold.train_sample_ids.len()],
        );
        close(
            &refit_final.values.concat(),
            &direct.predict(&x[..fold.train_sample_ids.len()]),
            1e-9,
            "holdout refit",
        );
        // The single holdout fold is the validation score of this plan.
        let mut scored = first.cv;
        scored
            .collect_cross_fold_validation_scores(FoldPartitionMode::Resampled)
            .unwrap();
        assert!(scored.score_collector.iter().any(|report| report
            .fold_id
            .as_ref()
            .map(FoldId::as_str)
            == Some("avg")));

        // Perturbing the holdout rows changes their validation predictions
        // and nothing fitted.
        let (mut x2, mut y2) = (x.clone(), y.clone());
        for index in fold.train_sample_ids.len()..x.len() {
            x2[index]
                .iter_mut()
                .for_each(|value| *value = *value * 3.0 + 1.0);
            y2[index] += 100.0;
        }
        let second = run_fit_cv_and_refit(&plan, &Provider::new(&x2, &y2, &predict));
        assert_eq!(first.payloads.len(), 2);
        assert_eq!(first.payloads, second.payloads, "REFIT N4ME bytes");
        let train_rows = |ctx: &RunContext| {
            block(
                ctx.prediction_store.blocks(),
                PredictionPartition::Train,
                Some("fold:holdout"),
            )
            .values
            .clone()
        };
        assert_eq!(train_rows(&scored), train_rows(&second.cv));
        assert_ne!(
            block(
                scored.prediction_store.blocks(),
                PredictionPartition::Validation,
                Some("fold:holdout")
            )
            .values,
            block(
                second.cv.prediction_store.blocks(),
                PredictionPartition::Validation,
                Some("fold:holdout")
            )
            .values,
        );
    }

    #[test]
    fn node_timings_are_recorded_beside_unchanged_fingerprinted_results() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let y = rows(&fixture["y_train"]).concat();
        let predict = rows(&fixture["x_test"]);
        let plan = holdout_plan(x.len());
        let provider = Provider::new(&x, &y, &predict);
        let first = run_fit_cv_and_refit(&plan, &provider);
        let second = run_fit_cv_and_refit(&plan, &provider);
        // One timing per controller call: two nodes in FIT_CV and REFIT.
        for run in [&first, &second] {
            assert_eq!(run.cv.node_timings().len(), 2);
            assert_eq!(run.refit.node_timings().len(), 2);
            for timing in run.cv.node_timings().iter().chain(run.refit.node_timings()) {
                let operator = timing.operator_elapsed_ns.expect("native operator clock");
                assert!(operator <= timing.elapsed_ns);
            }
            assert!(run
                .cv
                .node_timings()
                .iter()
                .all(|t| t.fold_id.as_ref().map(FoldId::as_str) == Some("fold:holdout")));
        }
        // Timings never enter lineage, predictions or fitted bytes.
        let strip = |results: &[NodeResult]| {
            results
                .iter()
                .map(|result| {
                    let mut result = result.clone();
                    result.operator_elapsed_ns = None;
                    serde_json::to_string(&(&result.lineage, &result.predictions)).unwrap()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(strip(&first.refit_results), strip(&second.refit_results));
        assert_eq!(first.payloads, second.payloads);
        assert!(first
            .refit
            .lineage
            .records()
            .eq(second.refit.lineage.records()));
    }

    fn split_task(
        params: Value,
        n: usize,
        groups: Option<Vec<i64>>,
    ) -> dag_ml_core::SplitControllerTask {
        let envelope = envelope();
        let binding: DataBinding = serde_json::from_value(json!({
            "node_id": SOURCE, "input_name": "x", "request_id": "nir-to-tabular",
            "schema_fingerprint": envelope.schema_fingerprint,
            "plan_fingerprint": envelope.plan_fingerprint,
            "output_representation": "tabular_numeric", "feature_set_id": "x",
            "source_ids": ["nir"], "require_relations": false
        }))
        .unwrap();
        let provider = Provider::new(&[vec![0.0]], &[0.0], &[vec![0.0]]);
        dag_ml_core::SplitControllerTask {
            schema: dag_ml_core::SPLIT_CONTROLLER_TASK_SCHEMA.into(),
            split_id: "split:native".into(),
            controller_id: ControllerId::new("controller:n4m.splitter").unwrap(),
            params: serde_json::from_value(params).unwrap(),
            sample_ids: (0..n).map(|i| sample("", i)).collect(),
            group_codes: groups,
            data_identity: provider.training_data_identity(&binding).unwrap().unwrap(),
            data_binding: binding,
            task_fingerprint: "f".repeat(64),
        }
    }

    #[test]
    fn native_splitter_returns_deterministic_seeded_and_group_safe_folds() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let y = rows(&fixture["y_train"]).concat();
        let provider = Provider::new(&x, &y, &rows(&fixture["x_test"]));
        let controllers = controllers();
        let splitter = controllers
            .get(&ControllerId::new("controller:n4m.splitter").unwrap())
            .unwrap();
        let n = x.len();
        // Kennard-Stone: one deterministic holdout covering every row once.
        let ks = split_task(
            json!({"method_id": "splitters.kennard_stone", "test_size": 0.25}),
            n,
            None,
        );
        let first = splitter.invoke_split(&ks, &provider).unwrap();
        assert_eq!(first, splitter.invoke_split(&ks, &provider).unwrap());
        assert_eq!(first.folds.len(), 1);
        let mut rows_seen = first.folds[0]
            .train
            .iter()
            .chain(&first.folds[0].validation)
            .copied()
            .collect::<Vec<_>>();
        rows_seen.sort_unstable();
        assert_eq!(rows_seen, (0..n).collect::<Vec<_>>());
        for size in [0.0, 1.0] {
            let params = json!({"method_id": "splitters.kennard_stone", "test_size": size});
            let error = splitter.invoke_split(&split_task(params, n, None), &provider);
            let error = error.unwrap_err().to_string();
            let named = format!("`test_size` = {size:?}. Each fold needs training rows and");
            assert!(error.contains(&named), "{error}");
        }
        // Omission uses the published native seed.
        let unseeded = split_task(
            json!({"method_id": "splitters.kmeans", "test_size": 0.25}),
            n,
            None,
        );
        let mut default_seed = unseeded.clone();
        default_seed.params.insert("seed".into(), json!(0));
        assert_eq!(
            splitter.invoke_split(&unseeded, &provider).unwrap(),
            splitter.invoke_split(&default_seed, &provider).unwrap()
        );
        let seeded = split_task(
            json!({"method_id": "splitters.kmeans", "test_size": 0.25, "seed": 11}),
            n,
            None,
        );
        assert_eq!(
            splitter.invoke_split(&seeded, &provider).unwrap(),
            splitter.invoke_split(&seeded, &provider).unwrap()
        );
        // No splitter separates a group, whether it reads the groups or not.
        let groups = (0..n as i64).map(|i| i / 3).collect::<Vec<_>>();
        for params in [
            json!({"method_id": "splitters.kennard_stone", "test_size": 0.25}),
            json!({"method_id": "splitters.spxy_g_fold", "n_splits": 3}),
        ] {
            let grouped = split_task(params, n, Some(groups.clone()));
            let result = splitter.invoke_split(&grouped, &provider).unwrap();
            for fold in &result.folds {
                let train = fold.train.iter().map(|i| groups[*i]);
                let train = train.collect::<BTreeSet<_>>();
                assert!(fold.validation.iter().all(|i| !train.contains(&groups[*i])));
                assert_eq!(fold.train.len() + fold.validation.len(), n);
            }
        }
    }

    const AUGMENTER: &str = "augment:rows";

    fn data_port() -> Value {
        json!({"name": "x_out", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": ""})
    }

    /// `augmenter` (method, params) then one `model` (kind, method, params)
    /// over `folds` contiguous folds, under the declared augmentation policy
    /// pair; without an augmenter the model reads the data directly.
    fn augmented_plan(
        augmenter: Option<(&str, Value)>,
        policy: Option<(&str, &str)>,
        model: (&str, &str, Value),
        folds: usize,
        n: usize,
    ) -> Result<ExecutionPlan> {
        let prediction = json!({"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""});
        let model = node("model:cppls", model.0, model.1, model.2, prediction);
        let (nodes, edges) = match augmenter {
            Some((method_id, params)) => (
                vec![
                    node(AUGMENTER, "augmentation", method_id, params, data_port()),
                    model,
                ],
                vec![data_edge(AUGMENTER, "model:cppls")],
            ),
            None => (vec![model], Vec::new()),
        };
        let base = plan(nodes, edges, folds, n);
        let mut campaign = base.campaign.clone();
        if let Some((sample_scope, feature_scope)) = policy {
            campaign.shape_plans.insert(
                NodeId::new(AUGMENTER).unwrap(),
                serde_json::from_value(json!({
                    "node_id": AUGMENTER,
                    "augmentation_policy": {"sample_scope": sample_scope, "feature_scope": feature_scope}
                }))
                .unwrap(),
            );
        }
        build_execution_plan(
            "plan:n4m.augmented",
            base.graph_plan.graph.clone(),
            campaign,
            &methods_estimator_controller_registry(&runtime()).unwrap(),
        )
    }

    fn cppls() -> (&'static str, &'static str, Value) {
        ("model", "models.pls.cppls", json!({"n_components": 3}))
    }

    fn fit_cv(plan: &ExecutionPlan, provider: &Provider) -> Result<(RunContext, Vec<NodeResult>)> {
        fit_cv_seeded(plan, provider, "run:n4m.augmented", 7)
    }

    fn fit_cv_seeded(
        plan: &ExecutionPlan,
        provider: &Provider,
        run_id: &str,
        seed: u64,
    ) -> Result<(RunContext, Vec<NodeResult>)> {
        let mut ctx = RunContext::new(RunId::new(run_id).unwrap(), Some(seed));
        ctx.variant_id = Some(plan.variants[0].variant_id.clone());
        let results = SequentialScheduler.execute_campaign_phase_with_data_provider(
            plan,
            &controllers(),
            provider,
            &mut ctx,
            Phase::FitCv,
        )?;
        Ok((ctx, results))
    }

    fn prediction_ids(
        ctx: &RunContext,
    ) -> Vec<(PredictionPartition, Option<FoldId>, Vec<SampleId>)> {
        ctx.prediction_store
            .blocks()
            .iter()
            .map(|block| {
                (
                    block.partition.clone(),
                    block.fold_id.clone(),
                    block.sample_ids.clone(),
                )
            })
            .collect()
    }

    #[test]
    fn appending_augmenter_fits_raw_and_generated_rows_and_scores_raw_rows_only() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let y = rows(&fixture["y_train"]).concat();
        let n = x.len();
        let provider = Provider::new(&x, &y, &rows(&fixture["x_test"]));
        let noise = || {
            (
                "augmentation.noise.gaussian_noise",
                json!({"sigma": 0.05, "seed": 11}),
            )
        };
        let plan =
            augmented_plan(Some(noise()), Some(("train_only", "none")), cppls(), 3, n).unwrap();
        let (ctx, results) = fit_cv(&plan, &provider).unwrap();
        let (raw_ctx, _) = fit_cv(
            &augmented_plan(None, None, cppls(), 3, n).unwrap(),
            &provider,
        )
        .unwrap();
        // Validation, Train and TrainPool rows equal those of the raw run.
        assert_eq!(prediction_ids(&ctx), prediction_ids(&raw_ctx));
        for fold in &plan.fold_set.as_ref().unwrap().folds {
            let augmenter = results
                .iter()
                .find(|r| {
                    r.node_id.as_str() == AUGMENTER
                        && r.lineage.fold_id.as_ref() == Some(&fold.fold_id)
                })
                .unwrap();
            assert_eq!(
                augmenter.lineage.fit_observation,
                Some(FitObservation::SampleAugmentation {
                    generated_count: fold.train_sample_ids.len(),
                    mixing: None,
                    origins: None
                })
            );
            // The model fitted raw rows then one generated row per origin.
            let train = fold
                .train_sample_ids
                .iter()
                .map(|id| {
                    id.as_str()
                        .trim_start_matches("sample:")
                        .parse::<usize>()
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let context = Context::new().unwrap();
            let mut params = Params::new(&context, noise().0).unwrap();
            params.set("sigma", &ParamValue::Double(0.05)).unwrap();
            params.set("seed", &ParamValue::Int(11)).unwrap();
            let raw_x = train.iter().map(|i| x[*i].clone()).collect::<Vec<_>>();
            let generated = roles::run_procedure(
                &context,
                noise().0,
                Some(&params),
                &FitInputs::new(
                    matrix(&NumericMatrix {
                        values: raw_x.concat(),
                        rows: raw_x.len(),
                        cols: raw_x[0].len(),
                    })
                    .unwrap(),
                ),
            )
            .unwrap()
            .double_matrix("X")
            .unwrap();
            let fit_x = raw_x
                .iter()
                .cloned()
                .chain(generated.data.chunks(generated.cols).map(<[f64]>::to_vec))
                .collect::<Vec<_>>();
            let fit_y = train
                .iter()
                .chain(&train)
                .map(|i| y[*i])
                .collect::<Vec<_>>();
            let validation = block(
                ctx.prediction_store.blocks(),
                PredictionPartition::Validation,
                Some(fold.fold_id.as_str()),
            );
            assert_eq!(validation.sample_ids, fold.validation_sample_ids);
            let validation_x = fold
                .validation_sample_ids
                .iter()
                .map(|id| {
                    x[id.as_str()
                        .trim_start_matches("sample:")
                        .parse::<usize>()
                        .unwrap()]
                    .clone()
                })
                .collect::<Vec<_>>();
            let flat = fit_x.concat();
            let mut cppls_params = Params::new(&context, "models.pls.cppls").unwrap();
            cppls_params.set_int("n_components", 3).unwrap();
            let mut cppls =
                Estimator::new(&context, "models.pls.cppls", Some(&cppls_params)).unwrap();
            cppls
                .fit(
                    &context,
                    &FitInputs::new(
                        MatrixRef::row_major(&flat, fit_x.len(), fit_x[0].len()).unwrap(),
                    )
                    .y(MatrixRef::row_major(&fit_y, fit_y.len(), 1).unwrap()),
                )
                .unwrap();
            let validation_flat = validation_x.concat();
            let expected = cppls
                .predict(
                    &context,
                    MatrixRef::row_major(
                        &validation_flat,
                        validation_x.len(),
                        validation_x[0].len(),
                    )
                    .unwrap(),
                )
                .unwrap();
            close(
                &validation.values.concat(),
                &expected.data,
                1e-9,
                "appended fit",
            );
        }

        // Changing validation rows never changes a fold's fitted quantities.
        let fold = &plan.fold_set.as_ref().unwrap().folds[0];
        let (mut x2, mut y2) = (x.clone(), y.clone());
        for id in &fold.validation_sample_ids {
            let i = id
                .as_str()
                .trim_start_matches("sample:")
                .parse::<usize>()
                .unwrap();
            x2[i].iter_mut().for_each(|v| *v = *v * 2.0 + 3.0);
            y2[i] -= 50.0;
        }
        let (perturbed, _) =
            fit_cv(&plan, &Provider::new(&x2, &y2, &rows(&fixture["x_test"]))).unwrap();
        let train_block = |ctx: &RunContext| {
            block(
                ctx.prediction_store.blocks(),
                PredictionPartition::Train,
                Some(fold.fold_id.as_str()),
            )
            .values
            .clone()
        };
        assert_eq!(train_block(&ctx), train_block(&perturbed));
    }

    #[test]
    fn appending_mixup_keeps_parents_in_the_fit_scope_and_refuses_classifiers_and_defaults() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let y = rows(&fixture["y_train"]).concat();
        let n = x.len();
        let provider = Provider::new(&x, &y, &rows(&fixture["x_test"]));
        let mixup = || {
            (
                "augmentation.mixup.mixup",
                json!({"alpha": 0.4, "seed": 3, "per_batch": false}),
            )
        };
        let plan =
            augmented_plan(Some(mixup()), Some(("train_only", "none")), cppls(), 3, n).unwrap();
        let (_, results) = fit_cv(&plan, &provider).unwrap();
        for fold in &plan.fold_set.as_ref().unwrap().folds {
            let observation = &results
                .iter()
                .find(|r| {
                    r.node_id.as_str() == AUGMENTER
                        && r.lineage.fold_id.as_ref() == Some(&fold.fold_id)
                })
                .unwrap()
                .lineage
                .fit_observation;
            let Some(FitObservation::SampleAugmentation {
                generated_count,
                mixing: Some(mixing),
                origins: None,
            }) = observation
            else {
                panic!("missing Mixup lineage")
            };
            assert_eq!(*generated_count, fold.train_sample_ids.len());
            assert!(mixing
                .iter()
                .all(|mix| fold.train_sample_ids.contains(&mix.partner)
                    && (0.0..=1.0).contains(&mix.primary_weight)));
        }
        let (first, _) = fit_cv(&plan, &provider).unwrap();
        let (second, _) = fit_cv(&plan, &provider).unwrap();
        assert_eq!(
            first
                .prediction_store
                .blocks()
                .iter()
                .map(|b| b.values.clone())
                .collect::<Vec<_>>(),
            second
                .prediction_store
                .blocks()
                .iter()
                .map(|b| b.values.clone())
                .collect::<Vec<_>>(),
            "seeded Mixup is deterministic"
        );
        // Mixed class targets, in-place Mixup and the default policy pair are refused.
        let classes = y
            .iter()
            .map(|v| if *v > y[0] { 1.0 } else { 0.0 })
            .collect::<Vec<_>>();
        let classifier = augmented_plan(
            Some(mixup()),
            Some(("train_only", "none")),
            (
                "model",
                "models.classification.pls_lda",
                json!({"n_components": 2}),
            ),
            3,
            n,
        )
        .unwrap();
        assert!(fit_cv(
            &classifier,
            &Provider::new(&x, &classes, &rows(&fixture["x_test"]))
        )
        .unwrap_err()
        .to_string()
        .contains("mixed class targets"));
        for policy in [
            Some(("none", "train_only")),
            Some(("train_only", "train_only")),
            None,
        ] {
            let plan = augmented_plan(Some(mixup()), policy, cppls(), 3, n).unwrap();
            assert!(fit_cv(&plan, &provider).is_err(), "{policy:?}");
        }
        let noise = (
            "augmentation.noise.gaussian_noise",
            json!({"sigma": 0.05, "seed": 11}),
        );
        assert!(fit_cv(
            &augmented_plan(Some(noise), None, cppls(), 3, n).unwrap(),
            &provider
        )
        .unwrap_err()
        .to_string()
        .contains("explicit augmentation policy"));
    }

    /// SHA-256 of row-major little-endian f64 values.
    fn f64_digest(values: &[f64]) -> String {
        let bytes = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        format!("{:x}", Sha256::digest(bytes))
    }

    #[test]
    fn appending_population_matches_the_shared_cross_binding_fixture() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
            "tests/fixtures/methods/examples/fixtures/augmentation/append_population.v1.json",
        );
        let mut shared: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let ids = serde_json::from_value::<Vec<SampleId>>(shared["sample_ids"].clone()).unwrap();
        let x = rows(&shared["x"]);
        let y = rows(&shared["y"]).concat();
        let mut provider = Provider::new(&x, &y, &x);
        provider.train = ids
            .iter()
            .cloned()
            .zip(x.iter().cloned().zip(y.iter().copied()))
            .collect();
        let augmenter = &shared["augmenter"];
        let learner = &shared["learner"];
        let learner_params = learner["params"].clone();
        let prediction = json!({"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""});
        let base = plan(
            vec![
                node(
                    AUGMENTER,
                    "augmentation",
                    augmenter["method_id"].as_str().unwrap(),
                    augmenter["params"].clone(),
                    data_port(),
                ),
                node(
                    "model:cppls",
                    "model",
                    learner["method_id"].as_str().unwrap(),
                    learner_params,
                    prediction,
                ),
            ],
            vec![data_edge(AUGMENTER, "model:cppls")],
            3,
            ids.len(),
        );
        let mut campaign = base.campaign.clone();
        let split = campaign.split_invocation.as_mut().unwrap();
        split.fold_set = Some(
            serde_json::from_value(json!({
                "id": "outer", "sample_ids": ids, "sample_groups": {},
                "folds": shared["folds"].as_array().unwrap().iter().map(|fold| {
                    let mut fold = fold.clone();
                    fold["metadata"] = json!({});
                    fold
                }).collect::<Vec<_>>()
            }))
            .unwrap(),
        );
        campaign.shape_plans.insert(
            NodeId::new(AUGMENTER).unwrap(),
            serde_json::from_value(json!({"node_id": AUGMENTER,
                "augmentation_policy": {"sample_scope": "train_only", "feature_scope": "none"}}))
            .unwrap(),
        );
        let plan = build_execution_plan(
            "plan:n4m.cross-binding",
            base.graph_plan.graph.clone(),
            campaign,
            &methods_estimator_controller_registry(&runtime()).unwrap(),
        )
        .unwrap();
        let (ctx, results) = fit_cv(&plan, &provider).unwrap();
        let mut expected = serde_json::Map::new();
        for fold in &plan.fold_set.as_ref().unwrap().folds {
            let Some(FitObservation::SampleAugmentation {
                mixing: Some(mixing),
                ..
            }) = &results
                .iter()
                .find(|r| {
                    r.node_id.as_str() == AUGMENTER
                        && r.lineage.fold_id.as_ref() == Some(&fold.fold_id)
                })
                .unwrap()
                .lineage
                .fit_observation
            else {
                panic!("missing Mixup lineage")
            };
            let validation = block(
                ctx.prediction_store.blocks(),
                PredictionPartition::Validation,
                Some(fold.fold_id.as_str()),
            );
            // The generated matrices: the declared procedure over this fold's
            // fit rows in view order, as the native augmenter node calls it.
            let context = Context::new().unwrap();
            let method = augmenter["method_id"].as_str().unwrap();
            let mut params = Params::new(&context, method).unwrap();
            let declared = &augmenter["params"];
            params
                .set(
                    "alpha",
                    &ParamValue::Double(declared["alpha"].as_f64().unwrap()),
                )
                .unwrap();
            params
                .set(
                    "k_neighbors",
                    &ParamValue::Int(declared["k_neighbors"].as_i64().unwrap()),
                )
                .unwrap();
            params
                .set("seed", &ParamValue::Int(declared["seed"].as_i64().unwrap()))
                .unwrap();
            params
                .set("return_lineage", &ParamValue::Bool(true))
                .unwrap();
            let fit = provider.dataset(&fold.train_sample_ids);
            let generated = roles::run_procedure(
                &context,
                method,
                Some(&params),
                &FitInputs::new(matrix(&fit.x).unwrap())
                    .y(matrix(fit.y.as_ref().unwrap()).unwrap()),
            )
            .unwrap();
            let partners = generated.int64_vector("partner_indices").unwrap();
            assert_eq!(
                partners
                    .iter()
                    .map(|row| fold.train_sample_ids[*row as usize].clone())
                    .collect::<Vec<_>>(),
                mixing
                    .iter()
                    .map(|mix| mix.partner.clone())
                    .collect::<Vec<_>>(),
                "the node called the procedure on the same rows"
            );
            expected.insert(
                fold.fold_id.to_string(),
                json!({
                    "generated_x_sha256": f64_digest(&generated.double_matrix("X").unwrap().data),
                    "generated_y_sha256": f64_digest(&generated.double_matrix("Y").unwrap().data),
                    "partners": mixing.iter().map(|mix| mix.partner.clone()).collect::<Vec<_>>(),
                    "primary_weights_sha256": f64_digest(&mixing.iter().map(|mix| mix.primary_weight).collect::<Vec<_>>()),
                    "generated_ids": dag_ml_core::runtime::generated_sample_ids(
                        &NodeId::new(AUGMENTER).unwrap(), &fold.train_sample_ids, Some(mixing)).unwrap(),
                    "validation_predictions": validation.values.concat(),
                }),
            );
        }
        if std::env::var_os("DAGML_REGENERATE_APPEND_FIXTURE").is_some() {
            shared["expected"] = Value::Object(expected);
            std::fs::write(&path, serde_json::to_string_pretty(&shared).unwrap() + "\n").unwrap();
            return;
        }
        assert_eq!(shared["expected"], Value::Object(expected));
    }

    fn row_index(id: &SampleId) -> usize {
        id.as_str().trim_start_matches("sample:").parse().unwrap()
    }

    /// One fit-scope `step` then CPPLS, under an optional augmentation policy.
    fn step_plan(
        step: Value,
        policy: Option<(&str, &str)>,
        root_seed: u64,
        n: usize,
    ) -> ExecutionPlan {
        let id = step["id"].as_str().unwrap().to_string();
        let prediction = json!({"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""});
        let model = node(
            "model:cppls",
            "model",
            "models.pls.cppls",
            json!({"n_components": 3}),
            prediction,
        );
        let base = plan(vec![step, model], vec![data_edge(&id, "model:cppls")], 3, n);
        let mut campaign = base.campaign.clone();
        campaign.root_seed = Some(root_seed);
        if let Some((sample_scope, feature_scope)) = policy {
            campaign.shape_plans.insert(
                NodeId::new(&id).unwrap(),
                serde_json::from_value(json!({"node_id": id,
                    "augmentation_policy": {"sample_scope": sample_scope, "feature_scope": feature_scope}}))
                .unwrap(),
            );
        }
        build_execution_plan(
            "plan:n4m.step",
            base.graph_plan.graph.clone(),
            campaign,
            &methods_estimator_controller_registry(&runtime()).unwrap(),
        )
        .unwrap()
    }

    fn noise(seed: i64) -> Value {
        node(
            AUGMENTER,
            "augmentation",
            "augmentation.noise.gaussian_noise",
            json!({"sigma": 0.05, "seed": seed}),
            data_port(),
        )
    }

    #[test]
    fn fit_scope_steps_are_invariant_to_validation_row_perturbation() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let y = rows(&fixture["y_train"]).concat();
        let x_test = rows(&fixture["x_test"]);
        let n = x.len();
        let mixup = node(
            AUGMENTER,
            "augmentation",
            "augmentation.mixup.mixup",
            json!({"alpha": 0.4, "seed": 3, "per_batch": false}),
            data_port(),
        );
        let steps = [
            (
                node(
                    "exclude:y",
                    "exclude",
                    "filters.y_outlier",
                    json!({}),
                    data_port(),
                ),
                None,
            ),
            (
                node(
                    "select:corr",
                    "transform",
                    "filters.correlation",
                    json!({"top_k": 5}),
                    data_port(),
                ),
                None,
            ),
            (noise(11), Some(("none", "train_only"))),
            (noise(11), Some(("train_only", "none"))),
            (mixup, Some(("train_only", "none"))),
        ];
        for (step, policy) in steps {
            let id = step["id"].as_str().unwrap().to_string();
            let plan = step_plan(step, policy, 7, n);
            let fold = plan.fold_set.as_ref().unwrap().folds[0].clone();
            let (mut x2, mut y2) = (x.clone(), y.clone());
            for sample_id in &fold.validation_sample_ids {
                let i = row_index(sample_id);
                x2[i].iter_mut().for_each(|v| *v = *v * 2.0 + 3.0);
                y2[i] -= 50.0;
            }
            // The step's fit observation (removed or generated rows), its
            // output handle's fitted effect on the model (Train predictions)
            // and the model's fit-row count never see validation rows.
            let observe = |provider: &Provider| {
                let (ctx, results) = fit_cv(&plan, provider).unwrap();
                let in_fold = |node: &str| {
                    results
                        .iter()
                        .find(|r| {
                            r.node_id.as_str() == node
                                && r.lineage.fold_id.as_ref() == Some(&fold.fold_id)
                        })
                        .unwrap()
                        .lineage
                        .clone()
                };
                (
                    in_fold(&id).fit_observation,
                    in_fold("model:cppls").metrics,
                    block(
                        ctx.prediction_store.blocks(),
                        PredictionPartition::Train,
                        Some(fold.fold_id.as_str()),
                    )
                    .values
                    .clone(),
                    block(
                        ctx.prediction_store.blocks(),
                        PredictionPartition::Validation,
                        Some(fold.fold_id.as_str()),
                    )
                    .values
                    .clone(),
                )
            };
            let base = observe(&Provider::new(&x, &y, &x_test));
            let perturbed = observe(&Provider::new(&x2, &y2, &x_test));
            assert_eq!(base.0, perturbed.0, "{id} {policy:?}: fit observation");
            assert_eq!(base.1, perturbed.1, "{id} {policy:?}: fit rows");
            assert_eq!(base.2, perturbed.2, "{id} {policy:?}: fitted state");
            assert_ne!(
                base.3, perturbed.3,
                "{id} {policy:?}: the perturbation is visible"
            );
        }
    }

    #[test]
    fn generated_rows_follow_the_node_seed_and_refuse_reordered_providers() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let y = rows(&fixture["y_train"]).concat();
        let x_test = rows(&fixture["x_test"]);
        let n = x.len();
        let provider = Provider::new(&x, &y, &x_test);
        let append = Some(("train_only", "none"));
        let train = |plan: &ExecutionPlan, run: &str, seed: u64| {
            let (ctx, _) = fit_cv_seeded(plan, &provider, run, seed).unwrap();
            ctx.prediction_store
                .blocks()
                .iter()
                .filter(|b| b.partition == PredictionPartition::Train)
                .map(|b| b.values.clone())
                .collect::<Vec<_>>()
        };
        let reference = train(&step_plan(noise(11), append, 7, n), "run:a", 7);
        // Another run, task seed and root seed: the same generated rows.
        assert_eq!(
            reference,
            train(&step_plan(noise(11), append, 7, n), "run:b", 99)
        );
        assert_eq!(
            reference,
            train(&step_plan(noise(11), append, 1234, n), "run:c", 5)
        );
        // Another node seed: other generated rows.
        assert_ne!(
            reference,
            train(&step_plan(noise(12), append, 7, n), "run:a", 7)
        );
        // A provider serving the fit rows in another order is refused.
        provider.reverse_fit.store(true, Ordering::SeqCst);
        assert!(fit_cv(&step_plan(noise(11), append, 7, n), &provider).is_err());
    }

    #[test]
    fn appended_rows_never_reach_scored_or_final_rows() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let y = rows(&fixture["y_train"]).concat();
        let n = x.len();
        let provider = Provider::new(&x, &y, &rows(&fixture["x_test"]));
        let aug = run_fit_cv_and_refit(
            &step_plan(noise(11), Some(("train_only", "none")), 7, n),
            &provider,
        );
        let raw = run_fit_cv_and_refit(
            &augmented_plan(None, None, cppls(), 3, n).unwrap(),
            &provider,
        );
        assert_eq!(prediction_ids(&aug.cv), prediction_ids(&raw.cv));
        assert_eq!(prediction_ids(&aug.refit), prediction_ids(&raw.refit));
        assert!(!prediction_ids(&aug.refit).is_empty());
        assert!(prediction_ids(&aug.cv)
            .iter()
            .chain(&prediction_ids(&aug.refit))
            .all(|(_, _, ids)| ids.iter().all(|id| !id.as_str().starts_with("aug:"))));
        // The REFIT model fitted every raw row plus one generated row each.
        let model = aug
            .refit_results
            .iter()
            .find(|r| r.node_id.as_str() == "model:cppls")
            .unwrap();
        assert_eq!(model.lineage.metrics["native_fit_rows"], (2 * n) as f64);
    }

    #[test]
    fn a_merge_of_appended_and_raw_rows_is_refused_at_plan_time() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let n = 12;
        let input = |name: &str| json!({"name": name, "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": ""});
        let join = json!({
            "id": "join:rows", "kind": "feature_join", "operator": null, "params": {},
            "ports": {"inputs": [input("augmented"), input("raw")], "outputs": [data_port()]},
            "metadata": {}, "seed_label": null
        });
        let model = node(
            "model:cppls",
            "model",
            "models.pls.cppls",
            json!({"n_components": 2}),
            json!({"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}),
        );
        let to = |source: &str, target: &str, port: &str| {
            let mut edge = data_edge(source, target);
            edge["target"]["port_name"] = json!(port);
            edge
        };
        let base = plan(
            vec![
                node(
                    SOURCE,
                    "transform",
                    "preprocessing.scatter.snv",
                    json!({}),
                    data_port(),
                ),
                noise(11),
                join,
                model,
            ],
            vec![
                data_edge(SOURCE, AUGMENTER),
                to(AUGMENTER, "join:rows", "augmented"),
                to(SOURCE, "join:rows", "raw"),
                data_edge("join:rows", "model:cppls"),
            ],
            3,
            n,
        );
        let mut campaign = base.campaign.clone();
        let rebuild = |campaign: CampaignSpec| {
            build_execution_plan(
                "plan:n4m.merge",
                base.graph_plan.graph.clone(),
                campaign,
                &methods_estimator_controller_registry(&runtime()).unwrap(),
            )
        };
        // In place, the join is admitted; appended rows cannot merge.
        let policy = |sample_scope: &str,
                      feature_scope: &str|
         -> dag_ml_core::policy::DataModelShapePlan {
            serde_json::from_value(json!({"node_id": AUGMENTER,
                "augmentation_policy": {"sample_scope": sample_scope, "feature_scope": feature_scope}}))
            .unwrap()
        };
        campaign.shape_plans.insert(
            NodeId::new(AUGMENTER).unwrap(),
            policy("none", "train_only"),
        );
        rebuild(campaign.clone()).unwrap();
        campaign.shape_plans.insert(
            NodeId::new(AUGMENTER).unwrap(),
            policy("train_only", "none"),
        );
        let error = rebuild(campaign).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("data merge with rows that were not augmented"),
            "{error}"
        );
    }

    /// A host splitter behind the generic invoke contract: it sees the task
    /// JSON only and calls the Methods kernel itself, as a Python or R host.
    struct HostSplitter {
        id: ControllerId,
        x: Vec<Vec<f64>>,
    }

    impl RuntimeController for HostSplitter {
        fn controller_id(&self) -> &ControllerId {
            &self.id
        }

        fn invoke(&self, _task: &NodeTask) -> Result<NodeResult> {
            unreachable!("a splitter runs in campaign PLAN only")
        }

        fn invoke_split(
            &self,
            task: &dag_ml_core::SplitControllerTask,
            _data_provider: &dyn RuntimeDataProvider,
        ) -> Result<dag_ml_core::SplitControllerResult> {
            let task: dag_ml_core::SplitControllerTask =
                serde_json::from_str(&serde_json::to_string(task)?)?;
            let method = task.params["method_id"].as_str().unwrap();
            let context = Context::new().unwrap();
            let mut params = Params::new(&context, method).unwrap();
            params
                .set(
                    "test_size",
                    &ParamValue::Double(task.params["test_size"].as_f64().unwrap()),
                )
                .unwrap();
            let rows = task
                .sample_ids
                .iter()
                .map(|id| self.x[row_index(id)].clone())
                .collect::<Vec<_>>();
            let x = NumericMatrix {
                values: rows.concat(),
                rows: rows.len(),
                cols: rows[0].len(),
            };
            let folds = roles::run_procedure(
                &context,
                method,
                Some(&params),
                &FitInputs::new(matrix(&x)?),
            )
            .unwrap()
            .folds()
            .unwrap();
            let indices = |values: Vec<i64>| values.into_iter().map(|v| v as usize).collect();
            Ok(dag_ml_core::SplitControllerResult {
                schema: dag_ml_core::SPLIT_CONTROLLER_RESULT_SCHEMA.into(),
                folds: folds
                    .into_iter()
                    .map(|fold| dag_ml_core::SplitFoldIndices {
                        train: indices(fold.train),
                        validation: indices(fold.test),
                    })
                    .collect(),
            })
        }
    }

    #[test]
    fn host_and_native_splitters_give_the_same_fold_set() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let y = rows(&fixture["y_train"]).concat();
        let n = x.len();
        let provider = Provider::new(&x, &y, &rows(&fixture["x_test"]));
        let controllers = controllers();
        let native = controllers
            .get(&ControllerId::new("controller:n4m.splitter").unwrap())
            .unwrap();
        let host = HostSplitter {
            id: ControllerId::new("controller:host.splitter").unwrap(),
            x: x.clone(),
        };
        let task = split_task(
            json!({"method_id": "splitters.kennard_stone", "test_size": 0.25}),
            n,
            None,
        );
        let native_result = native.invoke_split(&task, &provider).unwrap();
        let host_result = host.invoke_split(&task, &provider).unwrap();
        assert_eq!(host_result, native_result);
        let relations = dag_ml_core::SampleRelationSet {
            records: task
                .sample_ids
                .iter()
                .map(|id| {
                    dag_ml_core::SampleRelation::new(
                        dag_ml_core::ObservationId::new(format!("obs:{id}")).unwrap(),
                        id.clone(),
                    )
                })
                .collect(),
        };
        let invocation: dag_ml_core::SplitInvocation = serde_json::from_value(json!({
            "id": "split:native", "controller_id": "controller:n4m.splitter", "params": task.params
        }))
        .unwrap();
        let folds = |result| {
            dag_ml_core::fold_set_from_split_result(
                &task,
                result,
                &relations,
                &Default::default(),
                &invocation,
            )
            .unwrap()
        };
        assert_eq!(folds(&host_result), folds(&native_result));
    }

    #[test]
    fn conditional_input_requirements_follow_the_node_parameters_and_defaults() {
        let method: Arc<NativeMethod> = Arc::new(
            serde_json::from_value(json!({
                "method_id": "preprocessing.orthogonalization.epo", "kind": "estimator",
                "roles": ["transformer"], "capabilities": [],
                "inputs": {"x": "required", "y": "optional"},
                "required_when": [{"input": "y", "parameter": "differences", "values": ["regression"]}],
                "params": [{"name": "differences", "type": "enum", "choices": ["replicates", "regression"], "default": "replicates"}]
            }))
            .unwrap(),
        );
        let requirement = |params: Value| {
            method
                .under(&serde_json::from_value(params).unwrap())
                .inputs["y"]
                .clone()
        };
        assert_eq!(requirement(json!({})), "optional");
        assert_eq!(
            requirement(json!({"differences": "replicates"})),
            "optional"
        );
        assert_eq!(
            requirement(json!({"differences": "regression"})),
            "required"
        );
        let mut by_default = (*method).clone();
        by_default.params[0].default = Some(json!("regression"));
        assert_eq!(
            Arc::new(by_default).under(&BTreeMap::new()).inputs["y"],
            "required"
        );
    }

    #[test]
    fn a_filter_and_a_second_augmenter_can_follow_appended_rows() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let n = 12;
        let noise = |id: &str| {
            node(
                id,
                "augmentation",
                "augmentation.noise.gaussian_noise",
                json!({"sigma": 0.05, "seed": 11}),
                data_port(),
            )
        };
        let filter = node(
            "exclude:after",
            "exclude",
            "filters.y_outlier",
            json!({}),
            data_port(),
        );
        let model = node(
            "model:cppls",
            "model",
            "models.pls.cppls",
            json!({"n_components": 2}),
            json!({"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}),
        );
        let append = json!({"sample_scope": "train_only", "feature_scope": "none"});
        for second in [filter, noise("augment:second")] {
            let second_id = second["id"].as_str().unwrap().to_string();
            let base = plan(
                vec![noise(AUGMENTER), second, model.clone()],
                vec![
                    data_edge(AUGMENTER, &second_id),
                    data_edge(&second_id, "model:cppls"),
                ],
                3,
                n,
            );
            let mut campaign = base.campaign.clone();
            for id in [AUGMENTER, second_id.as_str()] {
                campaign.shape_plans.insert(
                    NodeId::new(id).unwrap(),
                    serde_json::from_value(json!({"node_id": id, "augmentation_policy": append}))
                        .unwrap(),
                );
            }
            let planned = build_execution_plan(
                "plan:n4m.order",
                base.graph_plan.graph.clone(),
                campaign,
                &methods_estimator_controller_registry(&runtime()).unwrap(),
            );
            planned.unwrap();
        }
    }

    #[test]
    fn models_bind_predictions_to_the_declared_output_port() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let predict = rows(&fixture["x_test"]);
        for (method, target) in [
            ("models.pls.cppls", "y_train"),
            ("models.classification.pls_logistic", "labels_train"),
        ] {
            let y = rows(&fixture[target]).concat();
            let provider = Provider::new(&x, &y, &predict);
            for port in ["oof", "y_hat"] {
                let plan = plan(
                    vec![node(
                        "model:port",
                        "model",
                        method,
                        json!({"n_components": 2}),
                        json!({"name": port, "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}),
                    )],
                    Vec::new(),
                    3,
                    x.len(),
                );
                let mut ctx = RunContext::new(RunId::new("run:n4m.ports").unwrap(), Some(7));
                ctx.variant_id = Some(plan.variants[0].variant_id.clone());
                let results = SequentialScheduler
                    .execute_campaign_phase_with_data_provider(
                        &plan,
                        &controllers(),
                        &provider,
                        &mut ctx,
                        Phase::FitCv,
                    )
                    .unwrap();
                assert!(!results.is_empty());
                for result in results {
                    assert_eq!(
                        result
                            .outputs
                            .keys()
                            .map(String::as_str)
                            .collect::<Vec<_>>(),
                        vec![port]
                    );
                    assert!(!result.predictions.is_empty());
                    assert!(result
                        .predictions
                        .iter()
                        .all(|block| block.producer_port.as_deref() == Some(port)));
                    assert!(result
                        .classification_probabilities
                        .iter()
                        .all(|block| block.producer_port.as_deref() == Some(port)));
                }
            }
        }
    }

    /// PREDICT replay of `plan` from its REFIT records and raw N4ME payloads in
    /// a fresh controller registration (a new process for the native states).
    fn replay_predict(
        plan: &ExecutionPlan,
        records: Vec<dag_ml_core::bundle::RefitArtifactRecord>,
        payloads: BTreeMap<ArtifactId, StateBytes>,
        provider: &Provider,
    ) -> Vec<PredictionBlock> {
        replay_results(plan, records, payloads, provider)
            .into_iter()
            .flat_map(|result| result.predictions)
            .collect()
    }

    fn replay_results(
        plan: &ExecutionPlan,
        records: Vec<dag_ml_core::bundle::RefitArtifactRecord>,
        payloads: BTreeMap<ArtifactId, StateBytes>,
        provider: &Provider,
    ) -> Vec<NodeResult> {
        let mut bundle = build_execution_bundle(
            BundleId::new("bundle:n4m.roles").unwrap(),
            plan,
            Some(plan.variants[0].variant_id.clone()),
            BTreeMap::new(),
            records,
        )
        .unwrap();
        bundle.raw_artifact_payloads = payloads.clone();
        let key = dag_ml_core::data::data_binding_requirement_key(
            &plan
                .node_plans
                .values()
                .find(|node| !node.data_bindings.is_empty())
                .unwrap()
                .node_id,
            "x",
        );
        let controllers = controllers();
        let mut ctx = RunContext::new(RunId::new("run:n4m.roles.predict").unwrap(), Some(7));
        let results = SequentialScheduler
            .execute_bundle_replay(
                BundleReplayExecution {
                    plan,
                    bundle: &bundle,
                    replay_request: &ReplayPhaseRequest {
                        bundle_id: bundle.bundle_id.clone(),
                        phase: Phase::Predict,
                        data_envelope_keys: vec![key.clone()],
                    },
                    prediction_cache_store: None,
                    controllers: &controllers,
                    data_provider: provider,
                    artifact_store: &HydratingStore {
                        controllers: &controllers,
                        payloads: &payloads,
                    },
                    data_envelopes: &BTreeMap::from([(key, envelope())]),
                },
                &mut ctx,
            )
            .unwrap();
        assert!(!results.is_empty());
        results
    }

    /// Direct `n4m::roles` reference of the graph: outlier filter on the
    /// training rows, SNV, then CPPLS; returns predictions for `predict_rows`.
    struct Direct {
        context: Context,
        snv: Estimator,
        cppls: Estimator,
        kept: Vec<bool>,
    }

    impl Direct {
        fn fit(x: &[Vec<f64>], y: &[f64]) -> Self {
            let context = Context::new().unwrap();
            let flat = x.concat();
            let x_view = MatrixRef::row_major(&flat, x.len(), x[0].len()).unwrap();
            let y_view = MatrixRef::row_major(y, y.len(), 1).unwrap();
            let mut filter = Estimator::new(&context, "filters.y_outlier", None).unwrap();
            filter
                .fit(&context, &FitInputs::new(x_view).y(y_view))
                .unwrap();
            let kept = filter.apply_mask(&context, x_view, Some(y_view)).unwrap();
            let x_kept = x
                .iter()
                .zip(&kept)
                .filter(|(_, keep)| **keep)
                .flat_map(|(row, _)| row.clone())
                .collect::<Vec<_>>();
            let y_kept = y
                .iter()
                .zip(&kept)
                .filter(|(_, keep)| **keep)
                .map(|(y, _)| *y)
                .collect::<Vec<_>>();
            let n = y_kept.len();
            let x_kept_view = MatrixRef::row_major(&x_kept, n, x[0].len()).unwrap();
            let y_kept_view = MatrixRef::row_major(&y_kept, n, 1).unwrap();
            let mut snv = Estimator::new(&context, "preprocessing.scatter.snv", None).unwrap();
            snv.fit(&context, &FitInputs::new(x_kept_view).y(y_kept_view))
                .unwrap();
            let x_snv = snv.transform(&context, x_kept_view).unwrap();
            let mut params = Params::new(&context, "models.pls.cppls").unwrap();
            params.set_int("n_components", 3).unwrap();
            let mut cppls = Estimator::new(&context, "models.pls.cppls", Some(&params)).unwrap();
            cppls
                .fit(
                    &context,
                    &FitInputs::new(MatrixRef::row_major(&x_snv.data, n, x_snv.cols).unwrap())
                        .y(y_kept_view),
                )
                .unwrap();
            Self {
                context,
                snv,
                cppls,
                kept,
            }
        }

        fn predict(&self, x: &[Vec<f64>]) -> Vec<f64> {
            let flat = x.concat();
            let x_view = MatrixRef::row_major(&flat, x.len(), x[0].len()).unwrap();
            let x_snv = self.snv.transform(&self.context, x_view).unwrap();
            self.cppls
                .predict(
                    &self.context,
                    MatrixRef::row_major(&x_snv.data, x.len(), x_snv.cols).unwrap(),
                )
                .unwrap()
                .data
        }
    }

    fn block<'a>(
        blocks: &'a [PredictionBlock],
        partition: PredictionPartition,
        fold: Option<&str>,
    ) -> &'a PredictionBlock {
        node_block(blocks, "model:cppls", partition, fold)
    }

    fn node_block<'a>(
        blocks: &'a [PredictionBlock],
        producer: &str,
        partition: PredictionPartition,
        fold: Option<&str>,
    ) -> &'a PredictionBlock {
        blocks
            .iter()
            .find(|block| {
                block.producer_node.as_str() == producer
                    && block.partition == partition
                    && block.fold_id.as_ref().map(|id| id.as_str()) == fold
            })
            .unwrap()
    }

    #[test]
    fn live_manifest_derives_every_graph_role_and_registers_executable_roles() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let runtime = runtime();
        let specs = methods_estimator_host_controller_specs(&runtime).unwrap();
        let registry = derive_host_controller_registry(&specs).unwrap();
        for role in crate::methods::contracts::controller_specs::N4M_GRAPH_ROLES {
            let manifest = registry
                .get(&ControllerId::new(n4m_controller_id(role).unwrap()).unwrap())
                .unwrap();
            assert_eq!(Some(manifest.operator_kind.clone()), role.node_kind());
            let native = NativeCatalog::live()
                .unwrap()
                .0
                .values()
                .filter(|method| match role {
                    N4mRole::Augmenter => method.augments(),
                    role => method.roles.contains(&role),
                })
                .map(|method| format!("n4m:{}", method.method_id))
                .collect::<BTreeSet<_>>();
            assert_eq!(manifest.operator_selectors[0].refs, native);
        }
        let controllers = controllers();
        for role in METHODS_ESTIMATOR_EXECUTABLE_ROLES {
            assert!(controllers
                .get(&ControllerId::new(n4m_controller_id(role).unwrap()).unwrap())
                .is_some());
        }
    }

    #[test]
    fn model_less_refit_returns_x_only_transform_and_filtered_output_identities() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let mut y = rows(&fixture["y_train"]).concat();
        y[5] = 1000.0;
        let predict = rows(&fixture["x_test"]);
        let mut provider = Provider::new(&x, &y, &predict);
        let sample_ids = provider.train.keys().cloned().collect::<Vec<_>>();
        let relations = dag_ml_core::SampleRelationSet {
            records: sample_ids
                .iter()
                .map(|id| {
                    dag_ml_core::SampleRelation::new(
                        dag_ml_core::ObservationId::new(format!("obs:{id}")).unwrap(),
                        id.clone(),
                    )
                })
                .collect(),
        };
        let mut envelope = envelope();
        envelope.relation_fingerprint = Some(relations.fingerprint().unwrap());
        envelope.coordinator_relations = Some(relations);
        envelope.data_content_fingerprint = Some("d".repeat(64));
        let registry = methods_estimator_controller_registry(&runtime()).unwrap();
        let controllers = controllers();
        for (kind, method, target_required) in [
            ("transform", "preprocessing.scatter.snv", false),
            ("exclude", "filters.y_outlier", true),
        ] {
            let cv = plan(
                vec![node(
                    SOURCE,
                    kind,
                    method,
                    json!({}),
                    json!({
                        "name":"x_out", "kind":"data", "representation":"tabular_numeric",
                        "cardinality":"one", "description":""
                    }),
                )],
                Vec::new(),
                3,
                x.len(),
            );
            let mut campaign = cv.campaign.clone();
            campaign.split_invocation = None;
            campaign
                .data_bindings
                .get_mut(&NodeId::new(SOURCE).unwrap())
                .unwrap()[0]
                .relation_fingerprint = envelope.relation_fingerprint.clone();
            let full = build_execution_plan(
                "plan:data-refit",
                cv.graph_plan.graph.clone(),
                campaign,
                &registry,
            )
            .unwrap();
            envelope.target_content_fingerprint = target_required.then(|| "e".repeat(64));
            provider.refit_envelope = Some(envelope.clone());
            let execute = |plan| {
                dag_ml_core::execute_initial_full_refit(
                    dag_ml_core::InitialFullRefitExecutionInput {
                        package_id: "package:data-refit".into(),
                        run_id: RunId::new("run:data-refit").unwrap(),
                        plan,
                        training_envelope: &envelope,
                        training_sample_ids: &sample_ids,
                        controllers: &controllers,
                        data_provider: &provider,
                        root_seed: None,
                        resource_limits: None,
                        scheduler: dag_ml_core::InitialRefitScheduler::Sequential,
                    },
                )
            };
            assert!(execute(&cv).is_err());
            let execution = execute(&full).unwrap();
            assert!(execution.scores.is_none());
            assert!(execution.package.outputs.is_empty());
            assert!(execution.package.data_identities.is_empty());
            assert_eq!(
                execution.package.input_data_identities[0].target_content_fingerprint,
                envelope.target_content_fingerprint
            );
            assert_eq!(execution.data_outputs.len(), 1);
            let result = &execution.data_outputs[0].output;
            if target_required {
                let Some(FitObservation::SampleFilter { removed_sample_ids }) =
                    &execution.results[0].lineage.fit_observation
                else {
                    panic!("missing filter evidence")
                };
                assert!(removed_sample_ids.contains(&sample("", 5)));
                assert_eq!(
                    result.sample_ids,
                    sample_ids
                        .iter()
                        .filter(|id| !removed_sample_ids.contains(id))
                        .cloned()
                        .collect::<Vec<_>>(),
                );
            } else {
                assert_eq!(result.sample_ids, sample_ids);
                assert_eq!(execution.package.raw_artifact_payloads.len(), 1);
            }
        }

        // Generated rows are fit-scope only: a data-only REFIT that would
        // export them (an appending augmenter's output) is refused (D4).
        let cv = plan(vec![noise(11)], Vec::new(), 3, x.len());
        let mut campaign = cv.campaign.clone();
        campaign.split_invocation = None;
        let augmenter = NodeId::new(AUGMENTER).unwrap();
        campaign.data_bindings.get_mut(&augmenter).unwrap()[0].relation_fingerprint =
            envelope.relation_fingerprint.clone();
        campaign.shape_plans.insert(
            augmenter.clone(),
            serde_json::from_value(json!({"node_id": AUGMENTER,
                "augmentation_policy": {"sample_scope": "train_only", "feature_scope": "none"}}))
            .unwrap(),
        );
        let full = build_execution_plan(
            "plan:data-refit.append",
            cv.graph_plan.graph.clone(),
            campaign,
            &registry,
        )
        .unwrap();
        envelope.target_content_fingerprint = Some("e".repeat(64));
        provider.refit_envelope = Some(envelope.clone());
        let error =
            dag_ml_core::execute_initial_full_refit(dag_ml_core::InitialFullRefitExecutionInput {
                package_id: "package:data-refit.append".into(),
                run_id: RunId::new("run:data-refit.append").unwrap(),
                plan: &full,
                training_envelope: &envelope,
                training_sample_ids: &sample_ids,
                controllers: &controllers,
                data_provider: &provider,
                root_seed: None,
                resource_limits: None,
                scheduler: dag_ml_core::InitialRefitScheduler::Sequential,
            });
        let Err(error) = error else {
            panic!("generated rows were exported")
        };
        assert!(error.to_string().contains("row identity"), "{error}");

        // A model-less plan has nothing to select on: several variants are refused.
        let mut campaign = cv.campaign.clone();
        campaign.split_invocation = None;
        campaign.data_bindings.get_mut(&augmenter).unwrap()[0].relation_fingerprint =
            envelope.relation_fingerprint.clone();
        campaign.generation = serde_json::from_value(json!({
            "strategy": "cartesian", "max_variants": 4,
            "dimensions": [{"name": "noise", "choices": [
                {"label": "a", "value": 1}, {"label": "b", "value": 2}
            ]}]
        }))
        .unwrap();
        let variants = build_execution_plan(
            "plan:data-refit.variants",
            cv.graph_plan.graph.clone(),
            campaign,
            &registry,
        )
        .unwrap();
        assert_eq!(variants.variants.len(), 2);
        let error =
            dag_ml_core::execute_initial_full_refit(dag_ml_core::InitialFullRefitExecutionInput {
                package_id: "package:data-refit.variants".into(),
                run_id: RunId::new("run:data-refit.variants").unwrap(),
                plan: &variants,
                training_envelope: &envelope,
                training_sample_ids: &sample_ids,
                controllers: &controllers,
                data_provider: &provider,
                root_seed: None,
                resource_limits: None,
                scheduler: dag_ml_core::InitialRefitScheduler::Sequential,
            });
        let Err(error) = error else {
            panic!("a model-less plan with several variants was refitted")
        };
        assert!(
            error.to_string().contains("one concrete no-splitter plan"),
            "{error}"
        );
    }

    #[test]
    fn supervised_filter_judges_observed_rows_and_passes_masked_placeholders() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let mut y = rows(&fixture["y_train"]).concat();
        // A genuine observed outlier, and a masked placeholder that would be
        // one if it were (wrongly) taken as an observation.
        y[5] = 1.0e3;
        y[7] = -1.0e3;
        let mut provider = Provider::new(&x, &y, &rows(&fixture["x_test"]));
        provider.masked = BTreeSet::from([sample("", 7)]);
        let data = json!({"name": "x_out", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": ""});
        let plan = plan(
            vec![
                node(SOURCE, "exclude", "filters.y_outlier", json!({}), data),
                node(
                    "model:cppls",
                    "model",
                    "models.pls.cppls",
                    json!({"n_components": 3}),
                    json!({"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}),
                ),
            ],
            vec![data_edge(SOURCE, "model:cppls")],
            3,
            x.len(),
        );
        let (_, results) = fit_cv(&plan, &provider).unwrap();
        let mut judged = 0;
        for result in results
            .iter()
            .filter(|result| result.node_id.as_str() == SOURCE)
        {
            let Some(FitObservation::SampleFilter { removed_sample_ids }) =
                &result.lineage.fit_observation
            else {
                panic!("missing filter evidence")
            };
            assert!(
                !removed_sample_ids.contains(&sample("", 7)),
                "a masked placeholder target must never be judged: {removed_sample_ids:?}"
            );
            let fold = plan
                .fold_set
                .as_ref()
                .unwrap()
                .folds
                .iter()
                .find(|fold| Some(&fold.fold_id) == result.lineage.fold_id.as_ref())
                .unwrap();
            if fold.train_sample_ids.contains(&sample("", 5)) {
                assert!(removed_sample_ids.contains(&sample("", 5)));
                judged += 1;
            }
        }
        assert!(judged > 0);
    }

    #[test]
    fn exclude_snv_cppls_graph_matches_direct_roles_and_replays_n4me() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let mut y = rows(&fixture["y_train"]).concat();
        // One gross target outlier the IQR filter must drop from training.
        y[5] = 1.0e3;
        let x_predict = rows(&fixture["x_test"]);
        let provider = Provider::new(&x, &y, &x_predict);
        let plan = plan(
            vec![
                node(
                    SOURCE,
                    "exclude",
                    "filters.y_outlier",
                    json!({}),
                    json!({"name": "x_out", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": ""}),
                ),
                node(
                    "transform:snv",
                    "transform",
                    "preprocessing.scatter.snv",
                    json!({}),
                    json!({"name": "x_out", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": ""}),
                ),
                node(
                    "model:cppls",
                    "model",
                    "models.pls.cppls",
                    json!({"n_components": 3}),
                    json!({"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}),
                ),
            ],
            vec![
                data_edge(SOURCE, "transform:snv"),
                data_edge("transform:snv", "model:cppls"),
            ],
            3,
            x.len(),
        );
        assert_eq!(
            plan.node_plans[&NodeId::new(SOURCE).unwrap()]
                .controller_id
                .as_str(),
            "controller:n4m.sample_filter"
        );
        let controllers = controllers();
        let mut ctx = RunContext::new(RunId::new("run:n4m.roles").unwrap(), Some(7));
        ctx.variant_id = Some(plan.variants[0].variant_id.clone());
        let fit_cv = SequentialScheduler
            .execute_campaign_phase_with_data_provider(
                &plan,
                &controllers,
                &provider,
                &mut ctx,
                Phase::FitCv,
            )
            .unwrap();
        // Validation, Train and TrainPool surfaces, each with its targets.
        for result in fit_cv
            .iter()
            .filter(|result| result.node_id.as_str() == "model:cppls")
        {
            assert_eq!(result.predictions.len(), 3);
            assert_eq!(result.regression_targets.len(), 3);
        }
        let fold_set = plan.fold_set.as_ref().unwrap();
        let index = |id: &SampleId| {
            id.as_str()
                .trim_start_matches("sample:")
                .parse::<usize>()
                .unwrap()
        };
        for fold in &fold_set.folds {
            let train = fold.train_sample_ids.iter().map(index).collect::<Vec<_>>();
            let validation = fold
                .validation_sample_ids
                .iter()
                .map(index)
                .collect::<Vec<_>>();
            let direct = Direct::fit(
                &train.iter().map(|i| x[*i].clone()).collect::<Vec<_>>(),
                &train.iter().map(|i| y[*i]).collect::<Vec<_>>(),
            );
            let actual = block(
                ctx.prediction_store.blocks(),
                PredictionPartition::Validation,
                Some(fold.fold_id.as_str()),
            );
            assert_eq!(actual.sample_ids, fold.validation_sample_ids);
            close(
                &actual.values.concat(),
                &direct.predict(&validation.iter().map(|i| x[*i].clone()).collect::<Vec<_>>()),
                1e-9,
                fold.fold_id.as_str(),
            );
            // The in-fold surface holds the filtered training rows; the
            // report-only pool appends the validation rows.
            let kept = train
                .iter()
                .zip(&direct.kept)
                .filter(|(_, keep)| **keep)
                .map(|(i, _)| *i)
                .collect::<Vec<_>>();
            let pool = kept.iter().chain(&validation).copied().collect::<Vec<_>>();
            for (partition, expected) in [
                (PredictionPartition::Train, &kept),
                (PredictionPartition::TrainPool, &pool),
            ] {
                let actual = block(
                    ctx.prediction_store.blocks(),
                    partition.clone(),
                    Some(fold.fold_id.as_str()),
                );
                assert_eq!(
                    actual.sample_ids,
                    expected.iter().map(|i| sample("", *i)).collect::<Vec<_>>()
                );
                close(
                    &actual.values.concat(),
                    &direct.predict(&expected.iter().map(|i| x[*i].clone()).collect::<Vec<_>>()),
                    1e-9,
                    &format!("{partition:?} {}", fold.fold_id),
                );
            }
        }

        let mut store = InMemoryArtifactStore::new();
        let mut refit = RunContext::new(RunId::new("run:n4m.roles.refit").unwrap(), Some(7));
        refit.variant_id = Some(plan.variants[0].variant_id.clone());
        let refit_results = SequentialScheduler
            .execute_campaign_phase_with_data_provider_and_artifact_store(
                &plan,
                &controllers,
                &provider,
                &mut store,
                &mut refit,
                Phase::Refit,
            )
            .unwrap();
        // The Final surface is scored against its targets like a host model.
        let model_refit = refit_results
            .iter()
            .find(|result| result.node_id.as_str() == "model:cppls")
            .unwrap();
        assert_eq!(model_refit.regression_targets.len(), 1);
        let direct = Direct::fit(&x, &y);
        assert!(!direct.kept[5]);
        let final_block = block(
            refit.prediction_store.blocks(),
            PredictionPartition::Final,
            None,
        );
        let kept_ids = (0..x.len())
            .filter(|i| direct.kept[*i])
            .map(|i| sample("", i))
            .collect::<Vec<_>>();
        assert_eq!(final_block.sample_ids, kept_ids);
        let kept_x = (0..x.len())
            .filter(|i| direct.kept[*i])
            .map(|i| x[i].clone())
            .collect::<Vec<_>>();
        close(
            &final_block.values.concat(),
            &direct.predict(&kept_x),
            1e-9,
            "refit",
        );

        let records = store.refit_artifacts();
        assert_eq!(
            records
                .iter()
                .map(|record| (record.node_id.as_str(), record.controller_id.as_str()))
                .collect::<BTreeSet<_>>(),
            BTreeSet::from([
                ("model:cppls", "controller:n4m.regressor"),
                ("transform:snv", "controller:n4m.transformer"),
            ])
        );
        let mut payloads = BTreeMap::new();
        for record in &records {
            let controller = controllers.get(&record.controller_id).unwrap();
            let payload = controller
                .export_artifact_payload(&record.artifact.id)
                .unwrap()
                .unwrap();
            assert!(controller
                .export_artifact_payload(&record.artifact.id)
                .unwrap()
                .is_none());
            let descriptor = record
                .artifact
                .native_estimator_descriptor
                .as_ref()
                .unwrap();
            assert_eq!(record.artifact.kind, NATIVE_ESTIMATOR_ARTIFACT_KIND);
            assert_eq!(descriptor.format, "N4ME");
            assert_eq!(
                descriptor,
                &inspect_estimator_artifact(
                    &NativeCatalog::live().unwrap(),
                    &record.artifact,
                    &payload
                )
                .unwrap()
            );
            payloads.insert(record.artifact.id.clone(), payload);
        }
        let cppls = records
            .iter()
            .find(|record| record.node_id.as_str() == "model:cppls")
            .unwrap();
        let descriptor = cppls.artifact.native_estimator_descriptor.as_ref().unwrap();
        assert_eq!(descriptor.method_id, "models.pls.cppls");
        assert_eq!(descriptor.roles, vec![N4mRole::Regressor]);
        assert!(descriptor.capabilities.contains(&"predict".to_string()));
        let context = Context::new().unwrap();
        let reloaded = Estimator::from_n4me(&context, &payloads[&cppls.artifact.id]).unwrap();
        let snv = records
            .iter()
            .find(|record| record.node_id.as_str() == "transform:snv")
            .unwrap();
        let snv_reloaded = Estimator::from_n4me(&context, &payloads[&snv.artifact.id]).unwrap();
        let flat = x_predict.concat();
        let x_snv = snv_reloaded
            .transform(
                &context,
                MatrixRef::row_major(&flat, x_predict.len(), x_predict[0].len()).unwrap(),
            )
            .unwrap();
        close(
            &reloaded
                .predict(
                    &context,
                    MatrixRef::row_major(&x_snv.data, x_predict.len(), x_snv.cols).unwrap(),
                )
                .unwrap()
                .data,
            &direct.predict(&x_predict),
            1e-12,
            "n4me round trip",
        );

        let predictions = replay_predict(&plan, records, payloads, &provider);
        let predicted = block(&predictions, PredictionPartition::Final, None);
        assert_eq!(
            predicted.sample_ids,
            (0..x_predict.len())
                .map(|i| sample("p", i))
                .collect::<Vec<_>>()
        );
        close(
            &predicted.values.concat(),
            &direct.predict(&x_predict),
            1e-12,
            "replayed predict",
        );
    }

    /// Direct `n4m::roles` reference of SNV then a PLS-logistic classifier.
    struct DirectClassifier {
        context: Context,
        snv: Estimator,
        classifier: Estimator,
    }

    impl DirectClassifier {
        fn fit(x: &[Vec<f64>], labels: &[i64]) -> Self {
            let context = Context::new().unwrap();
            let flat = x.concat();
            let x_view = MatrixRef::row_major(&flat, x.len(), x[0].len()).unwrap();
            let mut snv = Estimator::new(&context, "preprocessing.scatter.snv", None).unwrap();
            snv.fit(&context, &FitInputs::new(x_view)).unwrap();
            let x_snv = snv.transform(&context, x_view).unwrap();
            let mut params = Params::new(&context, "models.classification.pls_logistic").unwrap();
            params.set_int("n_components", 2).unwrap();
            let mut classifier = Estimator::new(
                &context,
                "models.classification.pls_logistic",
                Some(&params),
            )
            .unwrap();
            classifier
                .fit(
                    &context,
                    &FitInputs::new(
                        MatrixRef::row_major(&x_snv.data, x.len(), x_snv.cols).unwrap(),
                    )
                    .labels(labels),
                )
                .unwrap();
            Self {
                context,
                snv,
                classifier,
            }
        }

        fn features(&self, x: &[Vec<f64>]) -> n4m::Matrix {
            let flat = x.concat();
            self.snv
                .transform(
                    &self.context,
                    MatrixRef::row_major(&flat, x.len(), x[0].len()).unwrap(),
                )
                .unwrap()
        }

        fn labels(&self, x: &[Vec<f64>]) -> Vec<f64> {
            let features = self.features(x);
            self.classifier
                .predict_labels(
                    &self.context,
                    MatrixRef::row_major(&features.data, x.len(), features.cols).unwrap(),
                )
                .unwrap()
                .into_iter()
                .map(|label| label as f64)
                .collect()
        }

        fn probabilities(&self, x: &[Vec<f64>]) -> Vec<f64> {
            let features = self.features(x);
            self.classifier
                .predict_proba(
                    &self.context,
                    MatrixRef::row_major(&features.data, x.len(), features.cols).unwrap(),
                )
                .unwrap()
                .data
        }
    }

    #[test]
    fn classifier_graph_matches_direct_roles_and_replays_class_labels() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        // Non-contiguous class ids cross the ABI unchanged.
        let labels = rows(&fixture["labels_train"]).concat();
        let class_ids = labels.iter().map(|label| *label as i64).collect::<Vec<_>>();
        let x_predict = rows(&fixture["x_test"]);
        let provider = Provider::new(&x, &labels, &x_predict);
        let data_port = json!({"name": "x_out", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": ""});
        let oof_port = json!({"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""});
        let plan = plan(
            vec![
                node(
                    "transform:snv",
                    "transform",
                    "preprocessing.scatter.snv",
                    json!({}),
                    data_port,
                ),
                node(
                    "model:logistic",
                    "model",
                    "models.classification.pls_logistic",
                    json!({"n_components": 2}),
                    oof_port,
                ),
            ],
            vec![data_edge("transform:snv", "model:logistic")],
            3,
            x.len(),
        );
        assert_eq!(
            plan.node_plans[&NodeId::new("model:logistic").unwrap()]
                .controller_id
                .as_str(),
            "controller:n4m.classifier"
        );
        let controllers = controllers();
        let mut ctx = RunContext::new(RunId::new("run:n4m.classifier").unwrap(), Some(7));
        ctx.variant_id = Some(plan.variants[0].variant_id.clone());
        let fit_cv = SequentialScheduler
            .execute_campaign_phase_with_data_provider(
                &plan,
                &controllers,
                &provider,
                &mut ctx,
                Phase::FitCv,
            )
            .unwrap();
        let index = |id: &SampleId| {
            id.as_str()
                .trim_start_matches("sample:")
                .parse::<usize>()
                .unwrap()
        };
        let select = |ids: &[usize]| ids.iter().map(|i| x[*i].clone()).collect::<Vec<_>>();
        for fold in &plan.fold_set.as_ref().unwrap().folds {
            let train = fold.train_sample_ids.iter().map(index).collect::<Vec<_>>();
            let validation = fold
                .validation_sample_ids
                .iter()
                .map(index)
                .collect::<Vec<_>>();
            let pool = train.iter().chain(&validation).copied().collect::<Vec<_>>();
            let direct = DirectClassifier::fit(
                &select(&train),
                &train.iter().map(|i| class_ids[*i]).collect::<Vec<_>>(),
            );
            let target = NodeId::new("model:logistic").unwrap();
            let controller = controllers
                .get(&ControllerId::new("controller:n4m.classifier").unwrap())
                .unwrap();
            if fold.fold_id
                == plan
                    .fold_set
                    .as_ref()
                    .unwrap()
                    .folds
                    .last()
                    .unwrap()
                    .fold_id
            {
                // A refused next invocation must clear the preceding candidate's domain.
                let task: NodeTask = serde_json::from_value(json!({
                    "run_id":ctx.run_id,"node_plan":plan.node_plans[&target],
                    "phase":Phase::FitCv,"variant_id":null,"fold_id":fold.fold_id,"seed":null
                }))
                .unwrap();
                let error = controller
                    .invoke_with_data_provider_and_prediction_ports(&task, &provider, &[])
                    .unwrap_err();
                assert!(error
                    .to_string()
                    .contains("exactly one prediction output port"));
            } else {
                assert_eq!(
                    controller
                        .take_fitted_class_domain(&target, Phase::FitCv, Some(&fold.fold_id))
                        .unwrap(),
                    Some(direct.classifier.classes().unwrap())
                );
            }
            assert!(controller
                .take_fitted_class_domain(&target, Phase::FitCv, Some(&fold.fold_id))
                .unwrap()
                .is_none());
            let fold_id = Some(fold.fold_id.as_str());
            for (partition, expected) in [
                (PredictionPartition::Validation, &validation),
                (PredictionPartition::Train, &train),
                (PredictionPartition::TrainPool, &pool),
            ] {
                let actual = node_block(
                    ctx.prediction_store.blocks(),
                    "model:logistic",
                    partition,
                    fold_id,
                );
                assert_eq!(actual.values.concat(), direct.labels(&select(expected)));
            }
            // Validation probabilities also attest class-aware repeated-CV reduction.
            let result = fit_cv
                .iter()
                .find(|result| {
                    result.node_id.as_str() == "model:logistic"
                        && result.lineage.fold_id.as_ref().map(|id| id.as_str()) == fold_id
                })
                .unwrap();
            assert_eq!(
                result
                    .classification_probabilities
                    .iter()
                    .map(|block| block.partition.clone())
                    .collect::<Vec<_>>(),
                vec![
                    PredictionPartition::Validation,
                    PredictionPartition::Train,
                    PredictionPartition::TrainPool
                ]
            );
            for (block, expected) in
                result
                    .classification_probabilities
                    .iter()
                    .zip([&validation, &train, &pool])
            {
                assert_eq!(block.class_labels, vec![10.0, 20.0, 30.0]);
                close(
                    &block.values.concat(),
                    &direct.probabilities(&select(expected)),
                    1e-12,
                    "probabilities",
                );
            }
            assert_eq!(result.regression_targets.len(), 3);
        }

        let mut store = InMemoryArtifactStore::new();
        let mut refit = RunContext::new(RunId::new("run:n4m.classifier.refit").unwrap(), Some(7));
        refit.variant_id = Some(plan.variants[0].variant_id.clone());
        SequentialScheduler
            .execute_campaign_phase_with_data_provider_and_artifact_store(
                &plan,
                &controllers,
                &provider,
                &mut store,
                &mut refit,
                Phase::Refit,
            )
            .unwrap();
        let direct = DirectClassifier::fit(&x, &class_ids);
        let controller = controllers
            .get(&ControllerId::new("controller:n4m.classifier").unwrap())
            .unwrap();
        let target = NodeId::new("model:logistic").unwrap();
        assert_eq!(
            controller
                .take_fitted_class_domain(&target, Phase::Refit, None)
                .unwrap(),
            Some(direct.classifier.classes().unwrap())
        );
        assert!(controller
            .take_fitted_class_domain(&target, Phase::Refit, None)
            .unwrap()
            .is_none());
        let final_block = node_block(
            refit.prediction_store.blocks(),
            "model:logistic",
            PredictionPartition::Final,
            None,
        );
        assert_eq!(final_block.values.concat(), direct.labels(&x));
        let records = store.refit_artifacts();
        let mut payloads = BTreeMap::new();
        for record in &records {
            let payload = controllers
                .get(&record.controller_id)
                .unwrap()
                .export_artifact_payload(&record.artifact.id)
                .unwrap()
                .unwrap();
            payloads.insert(record.artifact.id.clone(), payload);
        }
        let classifier = records
            .iter()
            .find(|record| record.node_id.as_str() == "model:logistic")
            .unwrap();
        assert_eq!(
            classifier.artifact.id.as_str(),
            format!(
                "artifact:n4m:model:logistic:{}:refit",
                plan.variants[0].variant_id
            )
        );
        let descriptor = classifier
            .artifact
            .native_estimator_descriptor
            .as_ref()
            .unwrap();
        assert_eq!(descriptor.roles, vec![N4mRole::Classifier]);
        assert!(descriptor
            .capabilities
            .contains(&"predict_labels".to_string()));

        let predictions = replay_predict(&plan, records, payloads, &provider);
        let predicted = node_block(
            &predictions,
            "model:logistic",
            PredictionPartition::Final,
            None,
        );
        assert_eq!(predicted.values.concat(), direct.labels(&x_predict));
    }

    /// Published 0.10.0 returned the labels of the rows that it replayed. Rows
    /// without labels give class probabilities instead.
    #[test]
    fn replay_returns_the_labels_of_labelled_rows() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let x_predict = rows(&fixture["x_test"]);
        for (method, target) in [
            ("models.pls.cppls", "y_train"),
            ("models.classification.pls_logistic", "labels_train"),
        ] {
            let y = rows(&fixture[target]).concat();
            let mut provider = Provider::new(&x, &y, &x_predict);
            let plan = plan(
                vec![node(
                    "model:replay",
                    "model",
                    method,
                    json!({"n_components": 2}),
                    json!({"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}),
                )],
                Vec::new(),
                3,
                x.len(),
            );
            let controllers = controllers();
            let mut store = InMemoryArtifactStore::new();
            let mut ctx = RunContext::new(RunId::new("run:n4m.labelled").unwrap(), Some(7));
            ctx.variant_id = Some(plan.variants[0].variant_id.clone());
            SequentialScheduler
                .execute_campaign_phase_with_data_provider_and_artifact_store(
                    &plan,
                    &controllers,
                    &provider,
                    &mut store,
                    &mut ctx,
                    Phase::Refit,
                )
                .unwrap();
            let records = store.refit_artifacts();
            let payloads = records
                .iter()
                .map(|record| {
                    let payload = controllers
                        .get(&record.controller_id)
                        .unwrap()
                        .export_artifact_payload(&record.artifact.id)
                        .unwrap()
                        .unwrap();
                    (record.artifact.id.clone(), payload)
                })
                .collect::<BTreeMap<_, _>>();

            let bare = replay_results(&plan, records.clone(), payloads.clone(), &provider);
            assert_eq!(bare.len(), 1);
            assert!(bare[0].regression_targets.is_empty());
            assert_eq!(
                bare[0].classification_probabilities.len(),
                usize::from(target == "labels_train")
            );

            // The labels have no influence on the predictions.
            let labels = y[..x_predict.len()].to_vec();
            provider.predict_y = Some(labels.clone());
            let labelled = replay_results(&plan, records, payloads, &provider);
            assert_eq!(labelled[0].predictions, bare[0].predictions);
            assert!(labelled[0].classification_probabilities.is_empty());
            let [block] = labelled[0].regression_targets.as_slice() else {
                panic!("a labelled replay returns one target block");
            };
            assert_eq!(block.values.concat(), labels);
            assert_eq!(block.target_names, vec!["y".to_string()]);
            assert_eq!(
                block.unit_ids,
                (0..x_predict.len())
                    .map(|index| PredictionUnitId::Sample(sample("p", index)))
                    .collect::<Vec<_>>()
            );
        }
    }

    /// A seeded method runs natively with its seed unset (ABI 2.14 publishes
    /// such seeds as optional, `"default": null`) and with an explicit seed,
    /// and its REFIT state replays to the direct reference.
    #[test]
    fn seeded_method_runs_with_and_without_explicit_seed() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let y = rows(&fixture["y_train"]).concat();
        let x_predict = rows(&fixture["x_test"]);
        let provider = Provider::new(&x, &y, &x_predict);
        for params in [
            json!({"n_estimators": 5}),
            json!({"n_estimators": 5, "seed": 3}),
        ] {
            let plan = plan(
                vec![node(
                    "model:bagging",
                    "model",
                    "models.ensembles.bagging_pls",
                    params.clone(),
                    json!({"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}),
                )],
                Vec::new(),
                3,
                x.len(),
            );
            let controllers = controllers();
            let mut store = InMemoryArtifactStore::new();
            let mut ctx = RunContext::new(RunId::new("run:n4m.seeded").unwrap(), Some(7));
            ctx.variant_id = Some(plan.variants[0].variant_id.clone());
            SequentialScheduler
                .execute_campaign_phase_with_data_provider_and_artifact_store(
                    &plan,
                    &controllers,
                    &provider,
                    &mut store,
                    &mut ctx,
                    Phase::Refit,
                )
                .unwrap();
            let context = Context::new().unwrap();
            let mut native = Params::new(&context, "models.ensembles.bagging_pls").unwrap();
            native.set_int("n_estimators", 5).unwrap();
            if let Some(seed) = params.get("seed").and_then(Value::as_i64) {
                native.set_int("seed", seed).unwrap();
            }
            let mut direct =
                Estimator::new(&context, "models.ensembles.bagging_pls", Some(&native)).unwrap();
            let flat = x.concat();
            direct
                .fit(
                    &context,
                    &FitInputs::new(MatrixRef::row_major(&flat, x.len(), x[0].len()).unwrap())
                        .y(MatrixRef::row_major(&y, y.len(), 1).unwrap()),
                )
                .unwrap();
            let records = store.refit_artifacts();
            let payloads = records
                .iter()
                .map(|record| {
                    let payload = controllers
                        .get(&record.controller_id)
                        .unwrap()
                        .export_artifact_payload(&record.artifact.id)
                        .unwrap()
                        .unwrap();
                    (record.artifact.id.clone(), payload)
                })
                .collect();
            let predicted = replay_predict(&plan, records, payloads, &provider);
            let flat_predict = x_predict.concat();
            close(
                &node_block(
                    &predicted,
                    "model:bagging",
                    PredictionPartition::Final,
                    None,
                )
                .values
                .concat(),
                &direct
                    .predict(
                        &context,
                        MatrixRef::row_major(&flat_predict, x_predict.len(), x_predict[0].len())
                            .unwrap(),
                    )
                    .unwrap()
                    .data,
                1e-12,
                &format!("bagging {params}"),
            );
        }
    }

    #[test]
    fn classifier_refuses_non_integral_class_ids() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let mut labels = rows(&fixture["labels_train"]).concat();
        labels[0] = 10.5;
        let provider = Provider::new(&x, &labels, &rows(&fixture["x_test"]));
        let plan = plan(
            vec![node(
                "model:logistic",
                "model",
                "models.classification.pls_logistic",
                json!({"n_components": 2}),
                json!({"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}),
            )],
            Vec::new(),
            3,
            x.len(),
        );
        let mut ctx = RunContext::new(RunId::new("run:n4m.labels").unwrap(), Some(7));
        ctx.variant_id = Some(plan.variants[0].variant_id.clone());
        let error = SequentialScheduler
            .execute_campaign_phase_with_data_provider(
                &plan,
                &controllers(),
                &provider,
                &mut ctx,
                Phase::FitCv,
            )
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("whole class numbers of one target"),
            "{error}"
        );
    }

    /// PREDICT replay of the Python-written CPPLS N4ME (default parameters)
    /// through a one-node plan whose node sets `params`.
    fn python_cppls_replay(params: Value) -> (Vec<f64>, Vec<f64>) {
        let fixture = fixture();
        let case = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["method_id"] == "models.pls.cppls")
            .unwrap();
        assert!(case["params"].as_object().unwrap().is_empty());
        let x = rows(&fixture["x_train"]);
        let y = rows(&fixture["y_train"]).concat();
        let provider = Provider::new(&x, &y, &rows(&fixture["x_test"]));
        let plan = plan(
            vec![node(
                "model:cppls",
                "model",
                "models.pls.cppls",
                params,
                json!({"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}),
            )],
            Vec::new(),
            3,
            x.len(),
        );
        let node = &plan.node_plans[&NodeId::new("model:cppls").unwrap()];
        let payload = base64(case["n4me_base64"].as_str().unwrap());
        let descriptor = inspect_descriptor(
            &NativeCatalog::live().unwrap(),
            &node.controller_id,
            &payload,
        )
        .unwrap();
        let artifact = ArtifactRef {
            id: ArtifactId::new("artifact:n4m:model:cppls:python").unwrap(),
            kind: NATIVE_ESTIMATOR_ARTIFACT_KIND.to_string(),
            controller_id: node.controller_id.clone(),
            backend: Some(ArtifactBackend::Raw),
            uri: Some("methods/model_cppls.n4me".to_string()),
            content_fingerprint: Some(descriptor.artifact_sha256.clone()),
            size_bytes: Some(payload.len() as u64),
            plugin: None,
            plugin_version: None,
            abi_major: Some(METHODS_ABI_MAJOR),
            abi_min_minor: Some(METHODS_N4ME_MIN_ABI_MINOR),
            native_predictor_descriptor: None,
            native_estimator_descriptor: Some(descriptor),
        };
        let record = dag_ml_core::bundle::RefitArtifactRecord {
            node_id: node.node_id.clone(),
            controller_id: node.controller_id.clone(),
            artifact: artifact.clone(),
            params_fingerprint: node.params_fingerprint.clone(),
            training_loss_fingerprint: None,
            data_requirement_keys: vec!["model:cppls.x".to_string()],
            prediction_requirement_keys: Vec::new(),
            fold_id: None,
        };
        let predictions = replay_predict(
            &plan,
            vec![record],
            BTreeMap::from([(artifact.id, payload.into())]),
            &provider,
        );
        (
            block(&predictions, PredictionPartition::Final, None)
                .values
                .concat(),
            rows(&case["predict"]).concat(),
        )
    }

    #[test]
    fn python_trained_n4me_replays_through_controller_predict() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let (actual, expected) = python_cppls_replay(json!({}));
        close(&actual, &expected, 1e-12, "python n4me");
    }

    #[test]
    fn training_row_states_and_mismatched_replays_are_refused() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let y = rows(&fixture["y_train"]).concat();
        let provider = Provider::new(&x, &y, &rows(&fixture["x_test"]));
        let output = json!({"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""});
        let kernel = |params| {
            plan(
                vec![node(
                    "model:kernel",
                    "model",
                    "models.pls.kernel",
                    params,
                    output.clone(),
                )],
                Vec::new(),
                3,
                x.len(),
            )
        };
        let run = |plan: &ExecutionPlan, phase| {
            let mut ctx = RunContext::new(RunId::new("run:n4m.kernel").unwrap(), Some(7));
            ctx.variant_id = Some(plan.variants[0].variant_id.clone());
            let mut store = InMemoryArtifactStore::new();
            SequentialScheduler
                .execute_campaign_phase_with_data_provider_and_artifact_store(
                    plan,
                    &controllers(),
                    &provider,
                    &mut store,
                    &mut ctx,
                    phase,
                )
                .map(|_| (store, ctx))
        };
        let refused = run(&kernel(json!({})), Phase::FitCv)
            .err()
            .unwrap()
            .to_string();
        assert!(
            refused.contains(METHODS_ESTIMATOR_ALLOW_TRAINING_ROWS),
            "{refused}"
        );
        let unknown = run(
            &kernel(json!({"unsafe_flags": ["allow_everything"]})),
            Phase::FitCv,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(unknown.contains("unknown unsafe flag"), "{unknown}");
        let (store, ctx) = run(
            &kernel(json!({"unsafe_flags": [METHODS_ESTIMATOR_ALLOW_TRAINING_ROWS]})),
            Phase::Refit,
        )
        .unwrap();
        assert_eq!(store.refit_artifacts().len(), 1);
        assert!(ctx.lineage.records().any(|record| record
            .unsafe_flags
            .contains(METHODS_ESTIMATOR_ALLOW_TRAINING_ROWS)));

        // The operator routes to the regressor controller; the node's method
        // is only a transformer, which that controller refuses.
        let mut transformer = node(
            "model:cppls",
            "model",
            "models.pls.cppls",
            json!({}),
            output.clone(),
        );
        transformer["params"]["method_id"] = json!("preprocessing.scatter.snv");
        let wrong_role = run(
            &plan(vec![transformer], Vec::new(), 3, x.len()),
            Phase::FitCv,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(
            wrong_role.contains("is not a regressor estimator"),
            "{wrong_role}"
        );
        let cppls = |n_components: Value| {
            plan(
                vec![node(
                    "model:cppls",
                    "model",
                    "models.pls.cppls",
                    json!({"n_components": n_components}),
                    output.clone(),
                )],
                Vec::new(),
                3,
                x.len(),
            )
        };
        for inexact in [json!("two"), json!(2.5)] {
            let wrong_type = run(&cppls(inexact), Phase::FitCv)
                .err()
                .unwrap()
                .to_string();
            assert!(wrong_type.contains("n_components"), "{wrong_type}");
        }
        // A generator's integral binary64 value is an exact int.
        assert!(run(&cppls(json!(3.0)), Phase::FitCv).is_ok());

        let mismatch = std::panic::catch_unwind(|| python_cppls_replay(json!({"n_components": 3})))
            .err()
            .unwrap();
        let message = mismatch
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default();
        assert!(message.contains("does not match node method"), "{message}");
    }
    #[test]
    fn feature_graph_fitcv_matches_direct_training_only_msc_and_ascending_selectors() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let mut x = rows(&fixture["x_train"]);
        let y = rows(&fixture["y_train"]).concat();
        let nfit = x.len() - 6;
        // Deliberate validation shift exposes an accidental all-row MSC reference.
        for row in &mut x[nfit..] {
            for value in row {
                *value = *value * 1.7 + 3.0;
            }
        }
        let provider = Provider::new(&x, &y, &[]);
        let ids = (0..x.len()).map(|i| sample("", i)).collect::<Vec<_>>();
        let fit = provider.dataset(&ids[..nfit]);
        let validation = provider.dataset(&ids[nfit..]);
        // Configure the Core snapshot before feature preflight queries Methods.
        let registry = methods_estimator_controller_registry(&runtime()).unwrap();
        let admission = crate::methods::admit_portable_pipeline(&json!([
            {"class":"n4m.KennardStone"},
            {"branch":[
                {"name":"z_msc","steps":[{"class":"n4m.MSC"}]},
                {"name":"a_spa","steps":[{"class":"n4m.SPA","params":{"n_components":2,"top_k":2,"preset":"auswahl_0_9"}}]},
                {"name":"m_selector","steps":[{"class":"n4m.Selector","params":{"method":"spa_select","n_components":2,"method_params":{"top_k":2,"preset":"auswahl_0_9"}}}]}
            ]}, {"merge":"features"},
            {"model":{"class":"n4m.PLS","params":{"n_components":1,"scale":false}}}
        ])).unwrap();
        preflight_methods_feature_graph_for(
            crate::methods::PORTABLE_FEATURE_PROFILE,
            &admission.recipe,
            &admission.candidates,
        )
        .unwrap();
        let envelope = envelope();
        let binding: DataBinding = serde_json::from_value(json!({"node_id":"model:portable","input_name":"x","request_id":"nir-to-tabular",
            "schema_fingerprint":envelope.schema_fingerprint,"plan_fingerprint":envelope.plan_fingerprint,"relation_fingerprint":envelope.relation_fingerprint,
            "output_representation":"tabular_numeric","feature_set_id":"x","source_ids":["nir"],"require_relations":false})).unwrap();
        let folds = serde_json::from_value(json!({"id":"outer","sample_ids":ids,"partition_mode":"resampled","sample_groups":{},
            "folds":[{"fold_id":"fold:holdout","train_sample_ids":fit.sample_ids,"validation_sample_ids":validation.sample_ids,"metadata":{}}]})).unwrap();
        let join_manifest = registry
            .get(&ControllerId::new(METHODS_FEATURE_JOIN_CONTROLLER).unwrap())
            .unwrap();
        assert_eq!(
            join_manifest.fit_scope,
            dag_ml_core::ControllerFitScope::Stateless
        );
        assert!(!join_manifest
            .capabilities
            .contains(&dag_ml_core::ControllerCapability::EmitsArtifacts));
        assert_eq!(
            join_manifest.supported_phases,
            BTreeSet::from([Phase::FitCv, Phase::Refit])
        );
        let compiled =
            crate::methods::compile_portable_linear(&admission, binding, Some(folds), &registry)
                .unwrap();
        assert_eq!(
            compiled
                .graph
                .nodes
                .iter()
                .map(|node| node.kind.clone())
                .collect::<Vec<_>>(),
            vec![
                dag_ml_core::NodeKind::Transform,
                dag_ml_core::NodeKind::Transform,
                dag_ml_core::NodeKind::Transform,
                dag_ml_core::NodeKind::FeatureJoin,
                dag_ml_core::NodeKind::Model
            ]
        );
        let join = &compiled.graph.nodes[3];
        assert_eq!(
            join.params["branch_inputs_v1"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v["branch_id"].as_str().unwrap())
                .collect::<Vec<_>>(),
            vec!["z_msc", "a_spa", "m_selector"]
        );
        assert!(
            !join.metadata.contains_key("merge_mode"),
            "row-partition join path must remain uninvolved"
        );
        let plan = build_execution_plan(
            "plan:feature.direct",
            compiled.graph,
            compiled.campaign_template,
            &registry,
        )
        .unwrap();
        let controllers = controllers();
        let mut ctx = RunContext::new(RunId::new("run:feature.direct").unwrap(), Some(7));
        ctx.variant_id = Some(plan.variants[0].variant_id.clone());
        let results = SequentialScheduler
            .execute_campaign_phase_with_data_provider(
                &plan,
                &controllers,
                &provider,
                &mut ctx,
                Phase::FitCv,
            )
            .unwrap();
        assert!(
            results.iter().all(|result| result.artifacts.is_empty()),
            "FIT_CV exports no model"
        );
        let model_result = results
            .iter()
            .find(|result| result.node_id.as_str() == "model:portable")
            .unwrap();
        assert_eq!(
            model_result.lineage.metrics["native_fit_rows"], nfit as f64,
            "validation must never fit"
        );
        let joined = results
            .iter()
            .find(|r| r.node_id.as_str() == "portable:join:0")
            .unwrap();
        let blocks = &joined.shape_deltas[0].metadata["feature_blocks"];
        assert_eq!(
            blocks,
            &json!([{"branch_id":"z_msc","column_count":x[0].len()},
            {"branch_id":"a_spa","column_count":2},{"branch_id":"m_selector","column_count":2}])
        );
        let context = Context::new().unwrap();
        let mut fit_blocks = Vec::new();
        let mut validation_blocks = Vec::new();
        for branch in admission.recipe[0]["branch"].as_array().unwrap() {
            let step = &branch["steps"][0];
            let method = step["methodId"].as_str().unwrap();
            let mut params = Params::new(&context, method).unwrap();
            if method == "selection.spa" {
                params.set_int("n_components", 2).unwrap();
                params.set_int("top_k", 2).unwrap();
                params.set_enum("preset", "auswahl_0_9").unwrap();
            }
            let mut estimator = Estimator::new(&context, method, Some(&params)).unwrap();
            estimator
                .fit(
                    &context,
                    &FitInputs::new(matrix(&fit.x).unwrap())
                        .y(matrix(fit.y.as_ref().unwrap()).unwrap()),
                )
                .unwrap();
            let transformed_fit = owned(
                estimator
                    .transform(&context, matrix(&fit.x).unwrap())
                    .unwrap(),
            );
            let transformed_validation = owned(
                estimator
                    .transform(&context, matrix(&validation.x).unwrap())
                    .unwrap(),
            );
            if method == "selection.spa" {
                let mut selected = estimator.selected_indices().unwrap();
                selected.sort_unstable();
                for (row, actual) in transformed_fit.values.chunks(2).enumerate() {
                    assert_eq!(
                        actual,
                        selected
                            .iter()
                            .map(|i| fit.x.values[row * fit.x.cols + *i as usize])
                            .collect::<Vec<_>>()
                    );
                }
            }
            fit_blocks.push(with_features(&fit, transformed_fit));
            validation_blocks.push(with_features(&validation, transformed_validation));
        }
        let fit_join = join_feature_datasets(&fit_blocks.iter().collect::<Vec<_>>()).unwrap();
        let validation_join =
            join_feature_datasets(&validation_blocks.iter().collect::<Vec<_>>()).unwrap();
        let mut params = Params::new(&context, "models.pls.pls_regression").unwrap();
        for (name, value) in &admission.candidates[0] {
            let info = NativeCatalog::live().unwrap();
            let param = info
                .method("models.pls.pls_regression")
                .unwrap()
                .param(name)
                .unwrap()
                .native_type()
                .unwrap();
            params
                .set(name, &param_value(param, value).unwrap())
                .unwrap();
        }
        let mut estimator =
            Estimator::new(&context, "models.pls.pls_regression", Some(&params)).unwrap();
        estimator
            .fit(
                &context,
                &FitInputs::new(matrix(&fit_join.x).unwrap())
                    .y(matrix(fit_join.y.as_ref().unwrap()).unwrap()),
            )
            .unwrap();
        let expected = estimator
            .predict(&context, matrix(&validation_join.x).unwrap())
            .unwrap();
        let actual = ctx
            .prediction_store
            .blocks()
            .iter()
            .find(|b| {
                b.producer_node.as_str() == "model:portable"
                    && b.partition == PredictionPartition::Validation
            })
            .unwrap();
        assert_eq!(actual.sample_ids, validation.sample_ids);
        close(
            &actual.values.concat(),
            &expected.data,
            1e-10,
            "declared-order branch graph vs direct Methods",
        );
    }

    /// Compile one portable graph admission over a single holdout fold
    /// (`ids[..nfit]` fit, the rest validation) and run FIT_CV for one variant.
    fn run_portable_graph_fold(
        executable: &crate::methods::PortableLinearAdmission,
        provider: &Provider,
        ids: &[SampleId],
        nfit: usize,
        variant: usize,
        seed: u64,
    ) -> Result<(RunContext, Vec<NodeResult>)> {
        let envelope = envelope();
        let binding: DataBinding = serde_json::from_value(json!({"node_id":"model:portable","input_name":"x","request_id":"nir-to-tabular",
            "schema_fingerprint":envelope.schema_fingerprint,"plan_fingerprint":envelope.plan_fingerprint,"relation_fingerprint":envelope.relation_fingerprint,
            "output_representation":"tabular_numeric","feature_set_id":"x","source_ids":["nir"],"require_relations":false})).unwrap();
        let folds = serde_json::from_value(json!({"id":"outer","sample_ids":ids,"partition_mode":"resampled","sample_groups":{},
            "folds":[{"fold_id":"fold:holdout","train_sample_ids":&ids[..nfit],"validation_sample_ids":&ids[nfit..],"metadata":{}}]})).unwrap();
        let registry = methods_estimator_controller_registry(&runtime()).unwrap();
        let compiled =
            crate::methods::compile_portable_linear(executable, binding, Some(folds), &registry)?;
        let plan = build_execution_plan(
            "plan:portable.graph",
            compiled.graph,
            compiled.campaign_template,
            &registry,
        )?;
        let mut ctx = RunContext::new(
            RunId::new(format!("run:portable.graph.{variant}.{seed}"))?,
            Some(seed),
        );
        ctx.variant_id = Some(plan.variants[variant].variant_id.clone());
        let results = SequentialScheduler.execute_campaign_phase_with_data_provider(
            &plan,
            &controllers(),
            provider,
            &mut ctx,
            Phase::FitCv,
        )?;
        Ok((ctx, results))
    }

    fn train_augmentation(kind: &str, values: Value, seed: Value) -> Value {
        json!({"train_augmentation":{"class":"n4m.NativeXAugmentation",
            "params":{"kind":kind,"values":values,"seed":seed}}})
    }

    #[test]
    fn train_augmentation_fits_augmented_rows_and_scores_raw_rows_with_recipe_seeds() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let y = rows(&fixture["y_train"]).concat();
        let nfit = x.len() - 6;
        let provider = Provider::new(&x, &y, &[]);
        let ids = (0..x.len()).map(|i| sample("", i)).collect::<Vec<_>>();
        let fit = provider.dataset(&ids[..nfit]);
        let validation = provider.dataset(&ids[nfit..]);
        // dead_band: n_bands, width_low, width_high (int), noise_std,
        // probability (double), variation_scope (enum choice index).
        let definition = |dead_band: Value| {
            json!([
                {"class":"n4m.KennardStone"},
                train_augmentation("gaussian_noise", json!([0.05]), json!(11)),
                train_augmentation("dead_band", dead_band, json!(5.0)),
                {"class":"n4m.MSC"},
                {"model":{"class":"n4m.PLS","params":{"scale":false}},"_range_":[1,2,1],"param":"n_components"}
            ])
        };
        let admission =
            crate::methods::admit_portable_pipeline(&definition(json!([2, 2, 4, 0.01, 1.0, 0])))
                .unwrap();
        let resolved = preflight_methods_feature_graph_for(
            crate::methods::PORTABLE_FEATURE_PROFILE,
            &admission.recipe,
            &admission.candidates,
        )
        .unwrap();
        assert_eq!(resolved[0]["methodId"], "augmentation.noise.gaussian_noise");
        assert_eq!(resolved[0]["params"], json!({"sigma":0.05,"seed":11}));
        assert_eq!(resolved[1]["methodId"], "augmentation.scattering.dead_band");
        assert_eq!(
            resolved[1]["params"],
            json!({"n_bands":2,"width_low":2,"width_high":4,"noise_std":0.01,
                "probability":1.0,"variation_scope":"sample","seed":5})
        );
        for (resolved, declared) in resolved.iter().zip(&admission.recipe).take(2) {
            assert_eq!(
                resolved["train_augmentation"],
                declared["train_augmentation"]
            );
        }
        assert_eq!(resolved[2..], admission.recipe[2..]);
        // Live typing and naming refusals, by declared path, before any fit.
        for (values, kind, expected) in [
            (
                json!([2.5, 2, 4, 0.01, 1.0, 0]),
                "dead_band",
                "$.recipe[1].train_augmentation.params.values[0]",
            ),
            (
                json!([2, 2, 4, 0.01, 1.0, 2]),
                "dead_band",
                "$.recipe[1].train_augmentation.params.values[5]",
            ),
            (
                json!([2, 2, 4, 0.01, 1.0]),
                "dead_band",
                "$.recipe[1].train_augmentation.params.values: declares 5 values",
            ),
            (
                json!([0.1]),
                "no_such_augmenter",
                "$.recipe[1].train_augmentation.params.kind",
            ),
        ] {
            let mut declared =
                crate::methods::admit_portable_pipeline(&definition(values)).unwrap();
            declared.recipe[1]["train_augmentation"]["params"]["kind"] = json!(kind);
            let error = preflight_methods_feature_graph_for(
                crate::methods::PORTABLE_FEATURE_PROFILE,
                &declared.recipe,
                &declared.candidates,
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(expected), "{expected}: {error}");
        }
        // One of the four R spline renames resolves by unique live leaf.
        let mut spline = admission.clone();
        spline.recipe[1] = train_augmentation("spline_y_perturb", json!([-1, 0.005]), json!(3));
        let renamed = preflight_methods_feature_graph_for(
            crate::methods::PORTABLE_FEATURE_PROFILE,
            &spline.recipe,
            &spline.candidates,
        )
        .unwrap();
        assert_eq!(
            renamed[1]["methodId"],
            "augmentation.splines.spline_y_perturbations"
        );
        // A positional bool (`uniform`, after `spline_points`) is exactly 0 or 1.
        spline.recipe[1] = train_augmentation("spline_x_simplify", json!([8, 1]), json!(3));
        let simplified = preflight_methods_feature_graph_for(
            crate::methods::PORTABLE_FEATURE_PROFILE,
            &spline.recipe,
            &spline.candidates,
        )
        .unwrap();
        assert_eq!(
            simplified[1]["methodId"],
            "augmentation.splines.spline_x_simplification"
        );
        assert_eq!(
            simplified[1]["params"],
            json!({"spline_points":8,"uniform":true,"seed":3})
        );
        spline.recipe[1] = train_augmentation("spline_x_simplify", json!([8, 2]), json!(3));
        let error = preflight_methods_feature_graph_for(
            crate::methods::PORTABLE_FEATURE_PROFILE,
            &spline.recipe,
            &spline.candidates,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("$.recipe[1].train_augmentation.params.values[1]"),
            "{error}"
        );
        // The live Selector role is refused even without a `selection.` id,
        // which the pure prefix check cannot see.
        let variance = crate::methods::admit_portable_pipeline(&json!([
            {"class":"n4m.KennardStone"},
            train_augmentation("gaussian_noise", json!([0.05]), json!(11)),
            {"class":"n4m:filters.variance"},
            {"model":{"class":"n4m.PLS","params":{"scale":false}}}
        ]))
        .unwrap();
        let error = preflight_methods_feature_graph_for(
            crate::methods::PORTABLE_FEATURE_PROFILE,
            &variance.recipe,
            &variance.candidates,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("$.recipe[1]: train augmentation + feature selector"),
            "{error}"
        );

        // Direct reference: the declared procedures in order on the fold-train
        // rows in fold order, each with its own recipe seed; MSC (a learned
        // reference spectrum) and PLS fit on the augmented rows; every surface
        // is predicted on raw rows through that learned MSC state.
        let context = Context::new().unwrap();
        let procedure = |method: &str, named: &[(&str, ParamValue)], data: &NumericView| {
            let mut params = Params::new(&context, method).unwrap();
            for (name, value) in named {
                params.set(name, value).unwrap();
            }
            let result = roles::run_procedure(
                &context,
                method,
                Some(&params),
                &FitInputs::new(matrix(&data.x).unwrap()),
            )
            .unwrap();
            with_features(data, owned(result.double_matrix("X").unwrap()))
        };
        let noisy = procedure(
            "augmentation.noise.gaussian_noise",
            &[
                ("sigma", ParamValue::Double(0.05)),
                ("seed", ParamValue::Int(11)),
            ],
            &fit,
        );
        let augmented = procedure(
            "augmentation.scattering.dead_band",
            &[
                ("n_bands", ParamValue::Int(2)),
                ("width_low", ParamValue::Int(2)),
                ("width_high", ParamValue::Int(4)),
                ("noise_std", ParamValue::Double(0.01)),
                ("probability", ParamValue::Double(1.0)),
                ("variation_scope", ParamValue::Enum("sample".into())),
                ("seed", ParamValue::Int(5)),
            ],
            &noisy,
        );
        assert_ne!(augmented.x.values, fit.x.values, "augmentation must act");
        assert_eq!(augmented.sample_ids, fit.sample_ids);
        // As the owner transformer fits MSC (`preprocessing.scatter.msc`, no
        // declared parameters, optional y supplied): on the augmented rows.
        let mut msc = Estimator::new(&context, "preprocessing.scatter.msc", None).unwrap();
        msc.fit(
            &context,
            &FitInputs::new(matrix(&augmented.x).unwrap())
                .y(matrix(augmented.y.as_ref().unwrap()).unwrap()),
        )
        .unwrap();
        let transform = |data: &NumericView| {
            with_features(
                data,
                owned(msc.transform(&context, matrix(&data.x).unwrap()).unwrap()),
            )
        };
        let (fit_augmented, fit_raw, validation_raw) = (
            transform(&augmented),
            transform(&fit),
            transform(&validation),
        );
        let pool = union_rows(&fit_raw, &validation_raw);
        let mut executable = admission.clone();
        executable.recipe = resolved;
        let catalog = NativeCatalog::live().unwrap();
        let pls = catalog.method("models.pls.pls_regression").unwrap();
        // Distinct task seeds per candidate: augmentation must not depend on them.
        for (index, candidate) in admission.candidates.iter().enumerate() {
            let (ctx, results) = run_portable_graph_fold(
                &executable,
                &provider,
                &ids,
                nfit,
                index,
                7 + index as u64,
            )
            .unwrap();
            for result in results
                .iter()
                .filter(|r| r.lineage.controller_id.as_str() == "controller:n4m.augmenter")
            {
                assert!(result.artifacts.is_empty(), "augmenters export nothing");
            }
            assert_eq!(
                results
                    .iter()
                    .filter(|r| r.lineage.controller_id.as_str() == "controller:n4m.augmenter")
                    .count(),
                2
            );
            let model = results
                .iter()
                .find(|r| r.node_id.as_str() == "model:portable")
                .unwrap();
            assert_eq!(model.lineage.metrics["native_fit_rows"], nfit as f64);
            let mut params = Params::new(&context, "models.pls.pls_regression").unwrap();
            for (name, value) in candidate {
                let param_type = pls.param(name).unwrap().native_type().unwrap();
                params
                    .set(name, &param_value(param_type, value).unwrap())
                    .unwrap();
            }
            let mut estimator =
                Estimator::new(&context, "models.pls.pls_regression", Some(&params)).unwrap();
            estimator
                .fit(
                    &context,
                    &FitInputs::new(matrix(&fit_augmented.x).unwrap())
                        .y(matrix(fit_augmented.y.as_ref().unwrap()).unwrap()),
                )
                .unwrap();
            for (partition, rows) in [
                (PredictionPartition::Validation, &validation_raw),
                (PredictionPartition::Train, &fit_raw),
                (PredictionPartition::TrainPool, &pool),
            ] {
                let expected = estimator
                    .predict(&context, matrix(&rows.x).unwrap())
                    .unwrap();
                let actual = ctx
                    .prediction_store
                    .blocks()
                    .iter()
                    .find(|b| {
                        b.producer_node.as_str() == "model:portable" && b.partition == partition
                    })
                    .unwrap();
                assert_eq!(actual.sample_ids, rows.sample_ids);
                close(
                    &actual.values.concat(),
                    &expected.data,
                    1e-10,
                    &format!("{partition:?} on raw rows, candidate {index}"),
                );
            }
        }
    }

    #[test]
    fn feature_classification_preflight_uses_the_declared_live_terminal_role() {
        // A live registry lookup must use the same attested image as replay,
        // even when this test runs first in the process.
        let selected = runtime();
        let admission = crate::methods::admit_portable_pipeline(&json!([
            {"branch":[[{"class":"n4m.SNV"}],[{"class":"n4m.MSC"}]]},
            {"merge":"features"},{"model":{"class":"n4m.SparsePLSDA"}}
        ]))
        .unwrap();
        assert_eq!(
            preflight_methods_feature_graph_for(
                &admission.profile,
                &admission.recipe,
                &admission.candidates
            )
            .unwrap(),
            admission.recipe
        );
        let error = preflight_methods_feature_graph_for(
            crate::methods::PORTABLE_FEATURE_PROFILE,
            &admission.recipe,
            &admission.candidates,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("$.recipe[2]"), "{error}");
        assert!(error.contains("declared terminal role"), "{error}");
        let mut wrong_role = admission.recipe.clone();
        wrong_role[2]["methodId"] = json!("models.pls.pls_regression");
        let error = preflight_methods_feature_graph_for(
            &admission.profile,
            &wrong_role,
            &admission.candidates,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("$.recipe[2]"), "{error}");
        assert!(error.contains("declared terminal role"), "{error}");
        selected.ensure_process_binding().unwrap();
    }

    #[test]
    fn terminal_fit_inputs_reach_methods_which_alone_checks_width_and_use() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let fixture = fixture();
        let x = rows(&fixture["x_train"]);
        let y = rows(&fixture["y_train"]).concat();
        let nfit = x.len() - 6;
        let provider = Provider::new(&x, &y, &[]);
        let ids = (0..x.len()).map(|i| sample("", i)).collect::<Vec<_>>();
        let fit = provider.dataset(&ids[..nfit]);
        let validation = provider.dataset(&ids[nfit..]);
        let admit = |model: Value| {
            crate::methods::admit_portable_pipeline(
                &json!([{"class":"n4m.KennardStone"},{"model":model}]),
            )
            .unwrap()
        };
        let blocks = fixture["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect::<Vec<_>>();
        let groups = fixture["feature_groups"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect::<Vec<_>>();
        runtime();
        let context = Context::new().unwrap();
        for (model, method, keep_groups, inputs) in [
            (
                json!({"class":"n4m.MBPLS","params":{"n_components":2,"block_sizes":blocks}}),
                "models.multiblock.mb_pls",
                None,
                FitInputs::new(matrix(&fit.x).unwrap()).blocks(&blocks),
            ),
            (
                json!({"class":"n4m.GroupSparsePLS","params":{"n_components":2,"keep_groups":[1],"mode":"regression","group_assignment":groups}}),
                "models.sparse.group_sparse_pls",
                Some([1]),
                FitInputs::new(matrix(&fit.x).unwrap()).feature_groups(&groups),
            ),
        ] {
            let admission = admit(model);
            // The carrier supplies the required input; nothing is resolved.
            assert_eq!(
                preflight_methods_feature_graph_for(
                    crate::methods::PORTABLE_FEATURE_PROFILE,
                    &admission.recipe,
                    &admission.candidates
                )
                .unwrap(),
                admission.recipe
            );
            let (ctx, _) =
                run_portable_graph_fold(&admission, &provider, &ids, nfit, 0, 7).unwrap();
            let mut params = Params::new(&context, method).unwrap();
            params.set_int("n_components", 2).unwrap();
            if let Some(groups) = keep_groups {
                params.set_int_array("keep_groups", &groups).unwrap();
                params.set_enum("mode", "regression").unwrap();
            }
            let mut estimator = Estimator::new(&context, method, Some(&params)).unwrap();
            estimator
                .fit(
                    &context,
                    &inputs.y(matrix(fit.y.as_ref().unwrap()).unwrap()),
                )
                .unwrap();
            let expected = estimator
                .predict(&context, matrix(&validation.x).unwrap())
                .unwrap();
            let actual = ctx
                .prediction_store
                .blocks()
                .iter()
                .find(|b| {
                    b.producer_node.as_str() == "model:portable"
                        && b.partition == PredictionPartition::Validation
                })
                .unwrap();
            close(
                &actual.values.concat(),
                &expected.data,
                1e-10,
                &format!("{method} with its declared fit input"),
            );
        }
        // Methods refuses a width mismatch at the actual terminal fit.
        for (model, name) in [
            (
                json!({"class":"n4m.MBPLS","params":{"block_sizes":[4, 4]}}),
                "blocks",
            ),
            (
                json!({"class":"n4m.GroupSparsePLS","params":{"group_assignment":[0, 1]}}),
                "feature_groups",
            ),
        ] {
            let admission = admit(model);
            preflight_methods_feature_graph_for(
                crate::methods::PORTABLE_FEATURE_PROFILE,
                &admission.recipe,
                &admission.candidates,
            )
            .unwrap();
            let error = run_portable_graph_fold(&admission, &provider, &ids, nfit, 0, 7)
                .expect_err("Methods refuses this fit input")
                .to_string();
            assert!(error.contains("incompatible length"), "{error}");
            assert!(error.contains(name), "{error}");
        }
        // Reject unused inputs at admission before any native fit.
        let mut unused = admit(json!({"class":"n4m.PLS","params":{"n_components":2}}));
        let carrier = json!({"blocks":[4, 4, 4]});
        unused.recipe[0]["params"][crate::methods::METHODS_ESTIMATOR_FIT_INPUTS_PARAM] =
            carrier.clone();
        for candidate in &mut unused.candidates {
            candidate.insert(
                crate::methods::METHODS_ESTIMATOR_FIT_INPUTS_PARAM.into(),
                carrier.clone(),
            );
        }
        unused.profile = crate::methods::PORTABLE_FEATURE_PROFILE.into();
        unused.owner_profile = "feature_graph.v1".into();
        let error = preflight_methods_feature_graph_for(
            crate::methods::PORTABLE_FEATURE_PROFILE,
            &unused.recipe,
            &unused.candidates,
        )
        .expect_err("unused input")
        .to_string();
        assert!(error.contains("not used by this method"), "{error}");
        // A carrier key outside the closed set is refused before any fit.
        for candidate in &mut unused.candidates {
            candidate.insert(
                crate::methods::METHODS_ESTIMATOR_FIT_INPUTS_PARAM.into(),
                json!({"groups":[0, 1]}),
            );
        }
        let error = preflight_methods_feature_graph_for(
            crate::methods::PORTABLE_FEATURE_PROFILE,
            &unused.recipe,
            &unused.candidates,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("unknown fit input `groups`"), "{error}");
    }
}

#[cfg(test)]
mod mask_contract_tests {
    use super::*;
    use dag_ml_core::SampleId;

    #[test]
    fn target_projection_and_observed_row_selection_preserve_identity_and_masks() {
        let rows = NumericView {
            sample_ids: (0..3)
                .map(|i| SampleId::new(format!("s{i}")).unwrap())
                .collect(),
            x: NumericMatrix {
                rows: 3,
                cols: 1,
                values: vec![10., 20., 30.],
            },
            y: Some(NumericMatrix {
                rows: 3,
                cols: 2,
                values: vec![1., 11., 2., 0., 0., 13.],
            }),
            target_names: vec!["protein".into(), "moisture".into()],
            y_validity_masks: Some(vec![vec![true, true], vec![true, false], vec![false, true]]),
        };
        rows.validate("fixture", true).unwrap();
        let projected = target_column(&rows, 1).unwrap();
        assert_eq!(projected.target_names, vec!["moisture"]);
        assert_eq!(projected.y.as_ref().unwrap().values, vec![11., 0., 13.]);
        assert_eq!(
            projected.y_validity_masks,
            Some(vec![vec![true], vec![false], vec![true]])
        );
        let observed = keep_rows(&projected, &[true, false, true]);
        assert_eq!(
            observed.sample_ids,
            vec![rows.sample_ids[0].clone(), rows.sample_ids[2].clone()]
        );
        assert_eq!(observed.x.values, vec![10., 30.]);
        assert_eq!(observed.y.unwrap().values, vec![11., 13.]);
        assert!(target_column(&rows, 2).is_err());
        let mut malformed = rows.clone();
        malformed.y_validity_masks = Some(vec![vec![true]; 3]);
        assert!(malformed.validate("fixture", true).is_err());
        malformed.y_validity_masks = Some(vec![vec![true, true]; 2]);
        assert!(malformed.validate("fixture", true).is_err());
        malformed.y = None;
        assert!(malformed.validate("fixture", false).is_err());
    }
}

fn retain_feature_store(
    shared: &Arc<SharedState>,
    run_id: &RunId,
    variant_id: Option<&VariantId>,
) -> Result<Option<Arc<dyn std::fmt::Debug + Send + Sync>>> {
    let scope = FeatureScope {
        run_id: run_id.clone(),
        variant_id: variant_id.cloned(),
    };
    let mut store = shared
        .features
        .lock()
        .map_err(|_| lock_poisoned("feature store"))?;
    let resources = store.entry(scope.clone()).or_default();
    if let Some(previous) = &resources.lease {
        if let Some(lease) = previous.upgrade() {
            return Ok(Some(lease));
        }
        // A final drop may still be waiting on this lock. The new lease
        // starts with no handles from that execution.
        resources.handles.clear();
    }
    let lease = Arc::new(MethodsRunLease {
        shared: Arc::clone(shared),
        scope,
    });
    resources.lease = Some(Arc::downgrade(&lease));
    Ok(Some(lease))
}

/// Before the split and any fit: resolve every declared train augmentation
/// against the live augmenter procedures, then check every method's live role,
/// input requirements and typed parameters through the same native node
/// admission. Returns the executable recipe, where each augmentation entry
/// becomes `{"train_augmentation": <declared>, "methodId", "params"}`; the
/// declared recipe stays the canonical identity. No numerical operation or
/// estimator fit occurs here.
pub fn preflight_methods_feature_graph_for(
    profile: &str,
    recipe: &[serde_json::Value],
    candidates: &[BTreeMap<String, serde_json::Value>],
) -> Result<Vec<serde_json::Value>> {
    let terminal_role = match profile {
        crate::methods::PORTABLE_FEATURE_PROFILE => N4mRole::Regressor,
        crate::methods::PORTABLE_FEATURE_CLASSIFICATION_PROFILE => N4mRole::Classifier,
        _ => {
            return Err(DagMlError::RuntimeValidation(
                "unsupported feature graph profile".into(),
            ))
        }
    };
    let catalog = NativeCatalog::live()?;
    let context = Context::new().map_err(|e| native_error("context_create", e))?;
    #[allow(clippy::too_many_arguments)]
    fn check(
        step: &serde_json::Value,
        model: bool,
        path: &str,
        catalog: &NativeCatalog,
        context: &Context,
        extra: Option<&BTreeMap<String, serde_json::Value>>,
        augmented: bool,
        terminal_role: N4mRole,
    ) -> Result<()> {
        let invalid = |message: String| DagMlError::RuntimeValidation(format!("{path}: {message}"));
        let method = step["methodId"]
            .as_str()
            .ok_or_else(|| invalid("native methodId required".into()))?;
        let info = catalog.method(method)?;
        let role = if model {
            terminal_role
        } else if info.roles.contains(&N4mRole::Transformer) {
            N4mRole::Transformer
        } else {
            N4mRole::Selector
        };
        if !info.roles.contains(&role) {
            return Err(invalid(
                "feature graph requires preprocessing/selection and the declared terminal role"
                    .into(),
            ));
        }
        // The live role is the authority: any method resolved as a selector,
        // whatever its id, stays a residual combination with augmentation.
        if augmented && role == N4mRole::Selector {
            return Err(invalid(
                "train augmentation + feature selector remains a declared residual profile".into(),
            ));
        }
        let mut params: BTreeMap<String, serde_json::Value> =
            serde_json::from_value(step["params"].clone())?;
        if let Some(extra) = extra {
            params.extend(extra.clone());
        }
        // Per-column inputs a terminal model declares through its carrier.
        let supplied = params
            .get(METHODS_ESTIMATOR_FIT_INPUTS_PARAM)
            .and_then(serde_json::Value::as_object)
            .map(|carrier| carrier.keys().cloned().collect::<BTreeSet<_>>())
            .unwrap_or_default();
        if info.inputs.iter().any(|(name, requirement)| {
            requirement == "required"
                && !matches!(name.as_str(), "x" | "y" | "labels")
                && !supplied.contains(name)
        }) {
            return Err(invalid(
                "required physical axis or auxiliary fit input is unavailable in the feature graph"
                    .into(),
            ));
        }
        params.insert(ESTIMATOR_METHOD_PARAM.into(), serde_json::json!(method));
        let node = NodeMethod::from_params(
            &params,
            &dag_ml_core::NodeId::new("portable:preflight")?,
            role,
            catalog,
        )
        .map_err(|e| invalid(e.to_string()))?;
        node.estimator(context)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(())
    }
    /// One declared R augmentation, named and typed from the live manifest.
    fn resolve(
        step: &serde_json::Value,
        path: &str,
        catalog: &NativeCatalog,
        context: &Context,
    ) -> Result<serde_json::Value> {
        let path = format!("{path}.train_augmentation.params");
        let invalid = |at: &str, message: String| {
            DagMlError::RuntimeValidation(format!("{path}{at}: {message}"))
        };
        let declared = &step["train_augmentation"]["params"];
        let kind = declared["kind"]
            .as_str()
            .ok_or_else(|| invalid(".kind", "declared kind required".into()))?;
        // The only R vocabulary this owner maps: four spline names.
        let leaf = match kind {
            "spline_x_perturb" => "spline_x_perturbations",
            "spline_y_perturb" => "spline_y_perturbations",
            "spline_x_simplify" => "spline_x_simplification",
            "spline_curve_simplify" => "spline_curve_simplification",
            other => other,
        };
        let matches = catalog
            .0
            .values()
            .filter(|method| {
                method.kind.as_deref() == Some("procedure")
                    && method.roles.contains(&N4mRole::Augmenter)
                    && method.method_id.rsplit('.').next() == Some(leaf)
            })
            .collect::<Vec<_>>();
        let [info] = matches.as_slice() else {
            return Err(invalid(
                ".kind",
                format!(
                    "`{kind}` must name exactly one loaded Methods augmenter procedure with leaf `{leaf}`; found {}",
                    matches.len()
                ),
            ));
        };
        if let Some((name, _)) = info
            .inputs
            .iter()
            .find(|(name, requirement)| requirement.as_str() == "required" && name.as_str() != "x")
        {
            return Err(invalid(
                ".kind",
                format!(
                    "`{}` requires fit input `{name}`, unavailable to train augmentation",
                    info.method_id
                ),
            ));
        }
        if info.param("seed").is_none() {
            return Err(invalid(
                ".seed",
                format!("`{}` declares no seed parameter", info.method_id),
            ));
        }
        let values = declared["values"]
            .as_array()
            .ok_or_else(|| invalid(".values", "declared values required".into()))?;
        let names = info
            .params
            .iter()
            // NativeXAugmentation stores the positional prefix before seed.
            // Later named options belong to catalog recipes, not this wire vector.
            .take_while(|param| param.name != "seed")
            .collect::<Vec<_>>();
        if values.len() != names.len() {
            return Err(invalid(
                ".values",
                format!(
                    "declares {} values; `{}` takes {} ({})",
                    values.len(),
                    info.method_id,
                    names.len(),
                    names
                        .iter()
                        .map(|param| param.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ));
        }
        let mut native =
            Params::new(context, &info.method_id).map_err(|e| invalid("", e.to_string()))?;
        let mut named = serde_json::Map::new();
        for (index, (param, value)) in names.iter().zip(values).enumerate() {
            let at = format!(".values[{index}]");
            let (typed, json) = positional_value(param, value).ok_or_else(|| {
                invalid(
                    &at,
                    format!(
                        "`{}` is not a positional {} value (int: exact integer; bool: 0 or 1; enum: choice index)",
                        param.name, param.param_type
                    ),
                )
            })?;
            native
                .set(&param.name, &typed)
                .map_err(|e| invalid(&at, e.to_string()))?;
            named.insert(param.name.clone(), json);
        }
        // Always the declared recipe seed: never a task, candidate or root seed.
        let seed = declared["seed"]
            .as_u64()
            .filter(|seed| *seed < 1 << 53)
            .ok_or_else(|| invalid(".seed", "exact integer in 0..2^53-1 required".into()))?;
        native
            .set("seed", &ParamValue::Int(seed as i64))
            .map_err(|e| invalid(".seed", e.to_string()))?;
        named.insert("seed".into(), serde_json::json!(seed));
        // In the browser Methods validates the values when it runs the procedure.
        #[cfg(not(target_arch = "wasm32"))]
        native
            .validate(context)
            .map_err(|e| invalid("", e.to_string()))?;
        Ok(serde_json::json!({
            "train_augmentation": step["train_augmentation"],
            "methodId": info.method_id,
            "params": named,
        }))
    }
    let augmented = recipe
        .iter()
        .any(|step| step.get("train_augmentation").is_some());
    let mut resolved = Vec::with_capacity(recipe.len());
    for (i, step) in recipe.iter().enumerate() {
        if step.get("train_augmentation").is_some() {
            resolved.push(resolve(
                step,
                &format!("$.recipe[{i}]"),
                &catalog,
                &context,
            )?);
            continue;
        }
        if let Some(branches) = step.get("branch").and_then(serde_json::Value::as_array) {
            for branch in branches {
                for (j, step) in branch["steps"]
                    .as_array()
                    .ok_or_else(|| DagMlError::RuntimeValidation("branch steps required".into()))?
                    .iter()
                    .enumerate()
                {
                    check(
                        step,
                        false,
                        &format!("$.recipe[{i}].branch.{}[{j}]", branch["id"]),
                        &catalog,
                        &context,
                        None,
                        augmented,
                        terminal_role,
                    )?;
                }
            }
        } else if step.get("merge").is_none() {
            if i + 1 == recipe.len() {
                for params in candidates {
                    check(
                        step,
                        true,
                        &format!("$.recipe[{i}]"),
                        &catalog,
                        &context,
                        Some(params),
                        augmented,
                        terminal_role,
                    )?;
                }
            } else {
                check(
                    step,
                    false,
                    &format!("$.recipe[{i}]"),
                    &catalog,
                    &context,
                    None,
                    augmented,
                    terminal_role,
                )?;
            }
        }
        resolved.push(step.clone());
    }
    Ok(resolved)
}

struct MethodsFeatureJoinController {
    // A join of the signed graph has its columns in the order of its input ports.
    // Portable graphs separately carry their own branch_inputs_v1 contract.
    host_ports: BTreeMap<dag_ml_core::NodeId, Vec<String>>,
    id: ControllerId,
    shared: Arc<SharedState>,
}

/// Copy columns only after every branch agrees on population and targets.
fn join_feature_datasets(branches: &[&NumericView]) -> Result<NumericView> {
    let first = branches
        .first()
        .ok_or_else(|| DagMlError::RuntimeValidation("feature join requires inputs".into()))?;
    let same_targets =
        |left: &Option<NumericMatrix>, right: &Option<NumericMatrix>| match (left, right) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.rows == b.rows
                    && a.cols == b.cols
                    && a.values.len() == b.values.len()
                    && a.values
                        .iter()
                        .zip(&b.values)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
            }
            _ => false,
        };
    for data in branches {
        data.validate("feature join input", false)?;
        if data.sample_ids != first.sample_ids
            || !same_targets(&data.y, &first.y)
            || data.target_names != first.target_names
            || data.y_validity_masks != first.y_validity_masks
        {
            return Err(DagMlError::RuntimeValidation(
                "feature join requires identical ordered sample_ids, targets, names and masks"
                    .into(),
            ));
        }
    }
    let cols = branches.iter().try_fold(0usize, |n, data| {
        n.checked_add(data.x.cols).ok_or_else(|| {
            DagMlError::RuntimeValidation("feature join column count overflow".into())
        })
    })?;
    let len =
        first.x.rows.checked_mul(cols).ok_or_else(|| {
            DagMlError::RuntimeValidation("feature join matrix size overflow".into())
        })?;
    let mut values = Vec::with_capacity(len);
    for row in 0..first.x.rows {
        for data in branches {
            values.extend_from_slice(&data.x.values[row * data.x.cols..(row + 1) * data.x.cols]);
        }
    }
    Ok(with_features(
        first,
        NumericMatrix {
            rows: first.x.rows,
            cols,
            values,
        },
    ))
}

impl SharedState {
    /// The result of a join, which makes a table without a method or a fit.
    pub(super) fn emit_table(
        &self,
        task: &NodeTask,
        id: &ControllerId,
        table: Arc<FeatureSet>,
    ) -> Result<NodeResult> {
        let handle = HandleRef {
            handle: self.next_handle.fetch_add(1, Ordering::SeqCst) + 1,
            kind: HandleKind::Data,
            owner_controller: id.clone(),
        };
        self.note_output(task, &table);
        self.features
            .lock()
            .map_err(|_| lock_poisoned("feature store"))?
            .entry(FeatureScope::from_task(task))
            .or_default()
            .handles
            .insert(handle.handle, (id.clone(), table));
        MethodsEstimatorController::result_with_flags(
            id,
            task,
            BTreeMap::from([("x_out".into(), handle)]),
            Scores::default(),
            None,
            false,
        )
    }
}

/// Join the columns of branches that hold the same rows.
fn join_columns(branches: &[Arc<FeatureSet>]) -> Result<FeatureSet> {
    let fit = join_feature_datasets(&branches.iter().map(|b| &b.fit).collect::<Vec<_>>())?;
    let join_companion =
        |select: fn(&FeatureSet) -> Option<&NumericView>| -> Result<Option<NumericView>> {
            if branches.iter().all(|branch| select(branch).is_none()) {
                return Ok(None);
            }
            let rows = branches
                .iter()
                .map(|branch| {
                    let rows = select(branch).ok_or_else(|| {
                        DagMlError::RuntimeValidation(
                            "feature join prediction populations disagree".into(),
                        )
                    })?;
                    if rows.x.cols != branch.fit.x.cols {
                        return Err(DagMlError::RuntimeValidation(
                            "feature join fit/prediction widths disagree".into(),
                        ));
                    }
                    Ok(rows)
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Some(join_feature_datasets(&rows)?))
        };
    let validation = join_companion(|branch| branch.validation.as_ref())?;
    let test = join_companion(|branch| branch.test.as_ref())?;
    // After an augmentation, the original rows of every branch.
    let augmented = branches.iter().any(|branch| branch.fit_scoring.is_some());
    let fit_scoring = match augmented {
        true => join_companion(|branch| branch.fit_scoring.as_ref().or(Some(&branch.fit)))?,
        false => None,
    };
    Ok(FeatureSet {
        layout: Layout::joined(branches)?,
        fit,
        validation,
        test,
        fit_scoring,
        mixed_targets: branches.iter().any(|branch| branch.mixed_targets),
        rows: branches[0].rows.after_transform(),
    })
}

impl RuntimeController for MethodsFeatureJoinController {
    fn trial_rng_policy(&self, _: &dag_ml_core::NodePlan) -> RngPolicy {
        RngPolicy::IgnoresSeed
    }

    fn share_trial_output(
        &self,
        from: (&RunId, &VariantId),
        to: (&RunId, &VariantId),
        outputs: &BTreeMap<String, HandleRef>,
    ) -> Result<()> {
        self.shared.share_trial_output(from, to, outputs)
    }

    fn take_notes(&self) -> Result<Option<serde_json::Value>> {
        RunNote::take()
    }
    fn record_notes(&self, notes: serde_json::Value) -> Result<()> {
        self.shared.record_notes(notes)
    }
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }
    fn retain_run_resources(
        &self,
        run_id: &RunId,
        variant_id: Option<&VariantId>,
    ) -> Result<Option<Arc<dyn std::fmt::Debug + Send + Sync>>> {
        retain_feature_store(&self.shared, run_id, variant_id)
    }
    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        Err(DagMlError::RuntimeValidation(format!(
            "native feature join `{}` requires a data provider",
            task.node_plan.node_id
        )))
    }
    fn invoke_with_data_provider(
        &self,
        task: &NodeTask,
        provider: &dyn RuntimeDataProvider,
    ) -> Result<NodeResult> {
        let host_ports = self.host_ports.get(&task.node_plan.node_id);
        if task.node_plan.kind != dag_ml_core::NodeKind::FeatureJoin
            || !(task.node_plan.params.len() == 1
                || (host_ports.is_some() && task.node_plan.params.is_empty()))
        {
            return Err(DagMlError::RuntimeValidation(
                "native feature join requires FeatureJoin with only branch_inputs_v1".into(),
            ));
        }
        if !matches!(task.phase, Phase::FitCv | Phase::Refit | Phase::Predict) {
            return Err(unsupported_phase(task, task.phase));
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Input {
            branch_id: String,
            input: String,
        }
        let inputs: Vec<Input> = if let Some(value) = task.node_plan.params.get("branch_inputs_v1")
        {
            serde_json::from_value(value.clone())?
        } else if let Some(ports) = host_ports.filter(|_| task.node_plan.params.is_empty()) {
            ports
                .iter()
                .map(|port| Input {
                    branch_id: port.clone(),
                    input: port.clone(),
                })
                .collect()
        } else {
            return Err(DagMlError::RuntimeValidation(
                "feature join requires branch_inputs_v1".into(),
            ));
        };
        let mut branch_ids = BTreeSet::new();
        let mut keys = BTreeSet::new();
        for input in &inputs {
            if input.branch_id.is_empty()
                || !branch_ids.insert(&input.branch_id)
                || !keys.insert(format!("data:{}", input.input))
            {
                return Err(DagMlError::RuntimeValidation(
                    "feature join requires unique branch IDs and input ports".into(),
                ));
            }
        }
        // The scheduler also supplies source-qualified aliases. Bind only the
        // canonical data namespace; unknown canonical data ports still refuse.
        let canonical_keys = task
            .input_handles
            .keys()
            .filter(|key| key.starts_with("data:"))
            .cloned()
            .collect::<BTreeSet<_>>();
        // A view without a step reads the dataset itself, with its prediction rows.
        let from_dataset = |port: &str| {
            let mut bindings = task.node_plan.data_bindings.iter();
            bindings.any(|binding| {
                let rows = port.strip_prefix(binding.input_name.as_str());
                matches!(rows, Some("" | ":validation" | ":test"))
            })
        };
        keys.retain(|key| !from_dataset(&key["data:".len()..]));
        if inputs.is_empty()
            || !canonical_keys
                .iter()
                .filter(|key| !from_dataset(&key["data:".len()..]))
                .eq(&keys)
        {
            return Err(DagMlError::RuntimeValidation(
                "feature join input handles must exactly match branch_inputs_v1".into(),
            ));
        }
        let mut branches = Vec::new();
        for input in &inputs {
            if from_dataset(&input.input) {
                let features = self
                    .shared
                    .input_features(task, provider, &input.input, false);
                branches.push(features?);
                continue;
            }
            let handle = &task.input_handles[&format!("data:{}", input.input)];
            if handle.kind != HandleKind::Data
                || (host_ports.is_none()
                    && !matches!(
                        n4m_role_from_controller_id(handle.owner_controller.as_str()),
                        Some(N4mRole::Transformer | N4mRole::Selector)
                    ))
            {
                return Err(DagMlError::RuntimeValidation(
                    "feature join requires native preprocessing data handles".into(),
                ));
            }
            let store = self
                .shared
                .features
                .lock()
                .map_err(|_| lock_poisoned("feature store"))?;
            let scope = store.get(&FeatureScope::from_task(task));
            let data = scope.and_then(|scope| scope.get(handle)).ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "feature join handle is absent from this run, variant or controller".into(),
                )
            })?;
            drop(store);
            branches.push(self.shared.take_source(task, &input.input, data)?);
        }
        if !self.shared.reads_views(&task.node_plan.node_id) {
            missing_sources::presence_once(&mut branches);
        }
        // Inside a chain of a branch of rows, a join has the columns of the same rows.
        let rows = match self.shared.takes_rows(task) {
            true => None,
            false => row_branch::join_rows(&branches)?,
        };
        let column_counts = match &rows {
            Some(joined) => vec![joined.fit.x.cols; branches.len()],
            None => branches.iter().map(|b| b.fit.x.cols).collect(),
        };
        let joined = match rows {
            Some(joined) => joined,
            None => {
                let mut joined = join_columns(&branches)?;
                let node = &task.node_plan.node_id;
                self.shared
                    .name_views(node, &branches, &mut joined.layout)?;
                joined
            }
        };
        let blocks = serde_json::json!(inputs.iter().zip(&column_counts).map(|(input, count)| serde_json::json!({"branch_id":input.branch_id,"column_count":count})).collect::<Vec<_>>());
        let before = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(
                &serde_json::json!({"ordered_inputs":blocks})
            )?)
        );
        let after = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(
                &serde_json::json!({"joined_columns":joined.fit.x.cols})
            )?)
        );
        let mut result = self.shared.emit_table(task, &self.id, Arc::new(joined))?;
        result.shape_deltas.push(dag_ml_core::ShapeDelta {
            node_id: task.node_plan.node_id.clone(),
            kind: dag_ml_core::ShapeDeltaKind::Feature,
            before_fingerprint: before,
            after_fingerprint: after,
            metadata: BTreeMap::from([("feature_blocks".into(), blocks)]),
        });
        Ok(result)
    }
}

#[cfg(test)]
mod feature_join_alignment_tests {
    use super::*;

    #[test]
    fn join_refuses_permuted_branch_ids_and_never_recycles_targets_or_masks() {
        let data = NumericView {
            sample_ids: vec![
                dag_ml_core::SampleId::new("b").unwrap(),
                dag_ml_core::SampleId::new("a").unwrap(),
            ],
            x: NumericMatrix {
                rows: 2,
                cols: 1,
                values: vec![1., 2.],
            },
            y: Some(NumericMatrix {
                rows: 2,
                cols: 1,
                values: vec![4., 5.],
            }),
            target_names: vec!["y".into()],
            y_validity_masks: Some(vec![vec![true], vec![false]]),
        };
        let mut other = data.clone();
        other.sample_ids.reverse();
        let error = join_feature_datasets(&[&data, &other])
            .unwrap_err()
            .to_string();
        assert!(error.contains("identical ordered sample_ids"), "{error}");
        other = data.clone();
        other.y_validity_masks = Some(vec![vec![true], vec![true]]);
        assert!(join_feature_datasets(&[&data, &other]).is_err());
        other = data.clone();
        other.y.as_mut().unwrap().values[0] = 9.;
        assert!(join_feature_datasets(&[&data, &other]).is_err());
        let joined = join_feature_datasets(&[&data, &data]).unwrap();
        assert_eq!(joined.sample_ids, data.sample_ids);
        assert_eq!(joined.y, data.y);
        assert_eq!(joined.y_validity_masks, data.y_validity_masks);
        assert_eq!(joined.x.values, vec![1., 1., 2., 2.]);
    }
}

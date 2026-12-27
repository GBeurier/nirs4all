//! Methods training and replay over the generic DAG-ML execution API.
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::sync::{Mutex, MutexGuard};

use dag_ml_core::{
    build_portable_refit_package_v3, derive_portable_full_refit_target_plan,
    execute_portable_full_refit, ArtifactMaterializationRequest, ExecutionBundle, NumericMatrix,
    NumericView, PortableFullRefitExecutionInput, PortableRefitPackageV3,
    PortableRefitPackageV3BuildInput, PortableRefitRecipe, RuntimeArtifactStore, SampleId,
};
use dag_ml_core::{
    calibrate_attached_training_replay_with_derived_context, execute_attached_training_replay,
    execute_training, ArtifactLoadMode, AttachedTrainingReplayInput, BundleId,
    ConformalCalibrationTruth, ConformalMultiTargetPolicy, ConformalSmallSamplePolicy, DataBinding,
    DataMaterializationRequest, DataViewRequest, EnvelopeAttestedRuntimeDataProvider,
    ExternalDataPlanEnvelope, FittedArtifactMode, HandleRef, InMemoryArtifactStore,
    InMemoryDataProvider, NumericViewData, NumericViewRequest, PortablePredictorPackage, RunId,
    RuntimeControllerRegistry, RuntimeDataProvider, SampleRelationSet, TrainingExecutionInput,
    TrainingInfluenceManifest, TrainingOutcome, TrainingReplayOutcome, TrainingReplayRequest,
    TrainingRequest,
};
use dag_ml_core::{
    cv_refit::{compile_cv_refit_campaign, execute_cv_refit},
    ControllerId, DagMlError as CoreDagMlError, RegressionMetricKind, TrainingResourceLimits,
};
use nirs4all::methods::{
    execute_loaded_methods_portable_refit_replay_v3, MethodsPortablePredictorReplayInput,
    MethodsPortableRefitReplayInputV3,
};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

const PY_DATA_PROVIDER_CONTROLLER_ID: &str = "controller:python.data.provider";

/// Strict JSON representation of one raw, host-materialized Methods input.
///
/// Python remains the data owner: it supplies a finite row-major feature and
/// target matrix only after constructing the signed request/envelope. DAG-ML
/// remains the sole owner of scheduler-selected row views; this payload is
/// reindexed only by those views below and never by Python positions.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MethodsTrainingInputJson {
    sample_ids: Vec<String>,
    x: Vec<Vec<f64>>,
    #[serde(default)]
    y: Option<Vec<Vec<f64>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    y_validity_masks: Option<Vec<Vec<bool>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    operands: Option<nirs4all::methods::MethodsDatasetOperands>,
    target_names: Vec<String>,
    /// X and y given as bytes beside the JSON, shared by the heads. `x` is then empty and `y` absent.
    #[serde(skip)]
    matrices: Option<SharedMatrices>,
}

type SharedMatrices = std::sync::Arc<(NumericMatrix, Option<NumericMatrix>)>;

/// Row-major little-endian binary64 values, rows and columns. Python `bytes`
/// never change, and the values are copied before the call goes on.
type MatrixBytes<'py> = (Bound<'py, pyo3::types::PyBytes>, usize, usize);

/// The owner of the matrix validates its shape and its values.
fn matrix_from_bytes((bytes, rows, cols): MatrixBytes<'_>) -> NumericMatrix {
    let values = bytes.as_bytes().chunks_exact(8);
    let value = |bytes: &[u8]| f64::from_le_bytes(bytes.try_into().expect("8 bytes"));
    NumericMatrix {
        values: values.map(value).collect(),
        rows,
        cols,
    }
}

fn not_rectangular(label: &str) -> CoreDagMlError {
    CoreDagMlError::RuntimeValidation(format!(
        "native Methods training input `{label}` is not a non-empty rectangular matrix"
    ))
}

fn prepare_inputs<'a>(
    mut inputs: BTreeMap<String, MethodsTrainingInputJson>,
    require_targets: bool,
    bindings: &[DataBinding],
    envelopes: impl Fn(&str) -> Option<&'a SampleRelationSet>,
) -> dag_ml_core::Result<(
    BTreeMap<String, NumericView>,
    nirs4all::methods::MethodsOperandBindings,
)> {
    let mut store = BTreeMap::new();
    for binding in bindings {
        let key = dag_ml_core::data_binding_requirement_key(&binding.node_id, &binding.input_name);
        if let Some(input) = inputs.get_mut(&key) {
            let mut data = input.operands.take().unwrap_or_default();
            data.population.extend(input.sample_ids.iter().cloned());
            data.prepare(envelopes(&key).unwrap_or(&SampleRelationSet {
                records: Vec::new(),
            }))?;
            store.insert(key, std::sync::Arc::new(data));
        }
    }
    let views = inputs
        .into_iter()
        .map(|(key, input)| Ok((key, methods_dataset_from_json(input, require_targets)?)))
        .collect::<dag_ml_core::Result<_>>()?;
    Ok((views, store))
}

/// Strict X-only payload for the closed Methods terminal-prediction facade.
///
/// Deliberately unlike [`MethodsTrainingInputJson`], this has no optional
/// target field. `deny_unknown_fields` therefore makes an accidental `y`
/// payload a boundary refusal instead of silently retaining labels in an
/// inference operation.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct MethodsPredictInputJson {
    sample_ids: Vec<String>,
    x: Vec<Vec<f64>>,
    target_names: Vec<String>,
}

/// Native Methods numeric input provider for the Python binding.
///
/// This is deliberately separate from the generic Python callback provider.
/// A native controller can consume only explicit numeric views, while all
/// ordinary nodes keep using opaque host handles and callbacks. The wrapped
/// provider owns identity, relations and views; this layer only resolves the
/// scheduler-selected identities to the host-supplied rows.
pub(crate) struct MethodsInputProvider<P> {
    inner: P,
    inputs: BTreeMap<String, NumericView>,
    indices: BTreeMap<String, BTreeMap<SampleId, usize>>,
}

/// The W1 training lane's envelope-attested Methods provider.
type PyMethodsPlsTrainingProvider =
    MethodsInputProvider<EnvelopeAttestedRuntimeDataProvider<InMemoryDataProvider>>;

impl PyMethodsPlsTrainingProvider {
    fn data_handle_count(&self) -> usize {
        self.inner.inner().handle_records().len()
    }
    fn data_view_count(&self) -> usize {
        self.inner.inner().view_records().len()
    }
}
impl PyMethodsPlsTrainingProvider {
    fn attested(
        bindings: Vec<DataBinding>,
        envelopes: BTreeMap<String, ExternalDataPlanEnvelope>,
        inputs: BTreeMap<String, NumericView>,
    ) -> dag_ml_core::Result<Self> {
        let mut raw = InMemoryDataProvider::new(dag_ml_core::ControllerId::new(
            PY_DATA_PROVIDER_CONTROLLER_ID,
        )?);
        for envelope in envelopes.values().cloned() {
            raw.register_envelope(envelope)?;
        }
        let inner = EnvelopeAttestedRuntimeDataProvider::new(raw, bindings.clone(), envelopes)?;
        Self::new(inner, &bindings, inputs)
    }
}

impl<P: RuntimeDataProvider> MethodsInputProvider<P> {
    /// Wrap `inner` with host rows that exactly cover `bindings`.
    pub(crate) fn new(
        inner: P,
        bindings: &[DataBinding],
        inputs: BTreeMap<String, NumericView>,
    ) -> dag_ml_core::Result<Self> {
        let expected_keys = bindings
            .iter()
            .map(|binding| {
                dag_ml_core::data_binding_requirement_key(&binding.node_id, &binding.input_name)
            })
            .collect::<BTreeSet<_>>();
        let actual_keys = inputs.keys().cloned().collect::<BTreeSet<_>>();
        if expected_keys != actual_keys {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
                "native Methods training inputs must exactly cover runtime bindings (missing: [{}]; unexpected: [{}])",
                expected_keys
                    .difference(&actual_keys)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", "),
                actual_keys
                    .difference(&expected_keys)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", "),
            )));
        }
        for (key, dataset) in &inputs {
            // PREDICT inputs legitimately carry no target matrix. FIT_CV and
            // REFIT demand it again at the exact scheduler request below.
            dataset.validate(&format!("native Methods input `{key}`"), false)?;
        }
        let indices = inputs
            .iter()
            .map(|(key, data)| {
                (
                    key.clone(),
                    data.sample_ids
                        .iter()
                        .cloned()
                        .enumerate()
                        .map(|(i, id)| (id, i))
                        .collect(),
                )
            })
            .collect();
        Ok(Self {
            inner,
            inputs,
            indices,
        })
    }
}

/// Resolve identities once per request. Preflight checks indices without
/// gathering wide spectra, and the test request never gathers the fit again.
struct SelectedRows<'a> {
    dataset: &'a NumericView,
    sample_ids: &'a [SampleId],
    indices: Vec<usize>,
}

impl<'a> SelectedRows<'a> {
    fn resolve(
        dataset: &'a NumericView,
        index_by_id: &BTreeMap<SampleId, usize>,
        sample_ids: Option<&'a [SampleId]>,
        label: &str,
    ) -> dag_ml_core::Result<Self> {
        let sample_ids = sample_ids.ok_or_else(|| {
            dag_ml_core::DagMlError::RuntimeValidation(format!(
                "native Methods training {label} view lacks scheduler-selected sample identities"
            ))
        })?;
        let indices = sample_ids.iter().map(|sample_id| {
            index_by_id.get(sample_id).copied().ok_or_else(|| {
                dag_ml_core::DagMlError::RuntimeValidation(format!(
                    "native Methods training {label} view requests sample `{sample_id}` absent from its attested input"
                ))
            })
        }).collect::<dag_ml_core::Result<Vec<_>>>()?;
        Ok(SelectedRows {
            dataset,
            sample_ids,
            indices,
        })
    }

    fn materialize(self) -> NumericView {
        let Self {
            dataset,
            sample_ids,
            indices,
        } = self;
        let select = |matrix: &NumericMatrix| NumericMatrix {
            values: indices
                .iter()
                .flat_map(|index| {
                    let start = index * matrix.cols;
                    matrix.values[start..start + matrix.cols].iter().copied()
                })
                .collect(),
            rows: indices.len(),
            cols: matrix.cols,
        };
        NumericView {
            y_validity_masks: dataset
                .y_validity_masks
                .as_ref()
                .map(|masks| indices.iter().map(|i| masks[*i].clone()).collect()),
            sample_ids: sample_ids.to_vec(),
            x: select(&dataset.x),
            y: dataset.y.as_ref().map(select),
            target_names: dataset.target_names.clone(),
        }
    }
}

impl<P: RuntimeDataProvider> MethodsInputProvider<P> {
    fn input_for(
        &self,
        request: &NumericViewRequest,
    ) -> dag_ml_core::Result<(&NumericView, &BTreeMap<SampleId, usize>)> {
        request.validate()?;
        if !matches!(
            request.phase,
            dag_ml_core::Phase::Plan
                | dag_ml_core::Phase::FitCv
                | dag_ml_core::Phase::Refit
                | dag_ml_core::Phase::Predict
        ) {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "native Methods provider supports PLAN, FIT_CV, REFIT, and PREDICT only"
                    .to_string(),
            ));
        }
        if request.identity.is_none() {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "native Methods training requires a target-bound data identity".to_string(),
            ));
        }
        let key = dag_ml_core::data_binding_requirement_key(
            &request.binding.node_id,
            &request.binding.input_name,
        );
        let dataset = self.inputs.get(&key).ok_or_else(|| {
            dag_ml_core::DagMlError::RuntimeValidation(format!(
                "native Methods training has no input for `{key}`"
            ))
        })?;
        if dataset.y.is_none()
            && matches!(
                request.phase,
                dag_ml_core::Phase::FitCv | dag_ml_core::Phase::Refit
            )
        {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "native Methods training fit view requires targets".into(),
            ));
        }
        Ok((dataset, &self.indices[&key]))
    }

    fn rows_for<'a>(
        &'a self,
        request: &'a NumericViewRequest,
    ) -> dag_ml_core::Result<(SelectedRows<'a>, Option<SelectedRows<'a>>)> {
        let (dataset, indices) = self.input_for(request)?;
        let fit = SelectedRows::resolve(
            dataset,
            indices,
            request.fit_view.sample_ids.as_deref(),
            "fit",
        )?;
        let prediction = request
            .prediction_view
            .as_ref()
            .map(|view| {
                SelectedRows::resolve(dataset, indices, view.sample_ids.as_deref(), "prediction")
            })
            .transpose()?;
        Ok((fit, prediction))
    }
}

impl<P: RuntimeDataProvider> RuntimeDataProvider for MethodsInputProvider<P> {
    fn refit_sample_ids(
        &self,
        binding: &DataBinding,
    ) -> dag_ml_core::Result<Option<Vec<SampleId>>> {
        self.inner.refit_sample_ids(binding)
    }

    fn discard_view(&self, handle: &HandleRef) -> dag_ml_core::Result<()> {
        self.inner.discard_view(handle)
    }
    fn materialize(&self, request: &DataMaterializationRequest) -> dag_ml_core::Result<HandleRef> {
        self.inner.materialize(request)
    }

    fn make_view(&self, request: &DataViewRequest) -> dag_ml_core::Result<HandleRef> {
        self.inner.make_view(request)
    }

    fn make_view_attested(
        &self,
        request: &DataViewRequest,
    ) -> dag_ml_core::Result<dag_ml_core::AttestedDataView> {
        self.inner.make_view_attested(request)
    }

    fn training_data_identity(
        &self,
        binding: &DataBinding,
    ) -> dag_ml_core::Result<Option<dag_ml_core::TrainingDataIdentity>> {
        self.inner.training_data_identity(binding)
    }

    fn coordinator_relations(
        &self,
        binding: &DataBinding,
    ) -> dag_ml_core::Result<Option<SampleRelationSet>> {
        self.inner.coordinator_relations(binding)
    }

    fn predict_cohort(
        &self,
        binding: &DataBinding,
        phase: dag_ml_core::Phase,
    ) -> dag_ml_core::Result<Option<dag_ml_core::PredictCohort>> {
        self.inner.predict_cohort(binding, phase)
    }

    fn cv_test_cohort(
        &self,
        binding: &DataBinding,
    ) -> dag_ml_core::Result<Option<dag_ml_core::PredictCohort>> {
        self.inner.cv_test_cohort(binding)
    }

    fn numeric_view_capability(&self) -> dag_ml_core::Result<()> {
        Ok(())
    }

    fn preflight_numeric_view(&self, request: &NumericViewRequest) -> dag_ml_core::Result<()> {
        self.rows_for(request).map(|_| ())
    }

    fn numeric_view(&self, request: &NumericViewRequest) -> dag_ml_core::Result<NumericViewData> {
        let (fit, prediction) = self.rows_for(request)?;
        Ok(NumericViewData {
            fit: fit.materialize(),
            prediction: prediction.map(SelectedRows::materialize),
        })
    }

    fn numeric_prediction_view(
        &self,
        request: &NumericViewRequest,
    ) -> dag_ml_core::Result<NumericView> {
        let (dataset, indices) = self.input_for(request)?;
        let ids = request
            .prediction_view
            .as_ref()
            .and_then(|view| view.sample_ids.as_deref());
        Ok(SelectedRows::resolve(dataset, indices, ids, "prediction")?.materialize())
    }
}

/// Process-local resources which make the retained artifact handles and data
/// views meaningful. Field order intentionally drops the handle stores before
/// the Python-backed controller registry.
struct TrainingResources {
    artifact_store: InMemoryArtifactStore,
    data_provider: PyMethodsPlsTrainingProvider,
    controllers: RuntimeControllerRegistry,
}

/// Owning result of one native DAG-ML training run.
///
/// Portable JSON remains available after [`TrainingResult::detach`]. The
/// process-local controller callbacks, data-provider records and artifact
/// handles are retained until that explicit detach (or normal object drop).
#[pyclass(module = "nirs4all_core._native", name = "MethodsTrainingResult")]
pub struct TrainingResult {
    outcome: TrainingOutcome,
    // InMemoryDataProvider uses RefCell internally and is Send but not Sync.
    // The mutex makes the owning pyclass safely shareable across Python
    // threads without weakening the provider's single-operation semantics.
    resources: Mutex<Option<TrainingResources>>,
}

#[pymethods]
impl TrainingResult {
    /// Whether process-local callbacks, handles and provider state are retained.
    #[getter]
    fn is_attached(&self) -> PyResult<bool> {
        Ok(self.lock_resources()?.is_some())
    }

    /// Number of process-local refit artifact handles, or `None` after detach.
    #[getter]
    fn process_local_artifact_count(&self) -> PyResult<Option<usize>> {
        Ok(self
            .lock_resources()?
            .as_ref()
            .map(|resources| resources.artifact_store.len()))
    }

    /// Number of materialized data handles retained for replay/audit.
    #[getter]
    fn process_local_data_handle_count(&self) -> PyResult<Option<usize>> {
        Ok(self
            .lock_resources()?
            .as_ref()
            .map(|resources| resources.data_provider.data_handle_count()))
    }

    /// Number of materialized data-view handles retained for replay/audit.
    #[getter]
    fn process_local_data_view_count(&self) -> PyResult<Option<usize>> {
        Ok(self
            .lock_resources()?
            .as_ref()
            .map(|resources| resources.data_provider.data_view_count()))
    }

    /// Release every process-local resource while preserving portable output.
    ///
    /// Returns `True` only for the transition from attached to detached. Calling
    /// it again is safe and returns `False`.
    fn detach(&self) -> PyResult<bool> {
        // Take under the lock, then drop Python-backed controllers only after
        // releasing it. A callback finalizer may re-enter Python and must never
        // observe a mutex held by this method.
        let resources = {
            let mut guard = self.lock_resources()?;
            guard.take()
        };
        let detached = resources.is_some();
        drop(resources);
        Ok(detached)
    }

    /// Complete self-fingerprinted [`TrainingOutcome`] JSON.
    fn outcome_json(&self) -> PyResult<String> {
        serialize_json(&self.outcome)
    }

    /// Validated execution bundle JSON from the outcome.
    fn execution_bundle_json(&self) -> PyResult<String> {
        serialize_json(&self.outcome.execution_bundle)
    }

    /// Native score-set JSON from the outcome.
    fn score_set_json(&self) -> PyResult<String> {
        serialize_json(&self.outcome.score_set)
    }

    /// Resolved portable output blocks JSON from the outcome.
    fn outputs_json(&self) -> PyResult<String> {
        serialize_json(&self.outcome.outputs)
    }

    /// Portable refit artifact records JSON (never process-local handles).
    fn artifacts_json(&self) -> PyResult<String> {
        serialize_json(&self.outcome.execution_bundle.refit_artifacts)
    }

    /// Retained portable OOF cache payloads, if requested by the contract.
    fn portable_prediction_caches_json(&self) -> PyResult<Option<String>> {
        self.outcome
            .portable_prediction_caches
            .as_ref()
            .map(serialize_json)
            .transpose()
    }

    /// Export a signed portable predictor package JSON contract from the outcome.
    #[pyo3(signature = (
        package_id,
        fitted_artifact_mode = "allow_host_sidecar",
        artifact_load_mode = "host_sidecar"
    ))]
    fn portable_predictor_package_json(
        &self,
        package_id: &str,
        fitted_artifact_mode: &str,
        artifact_load_mode: &str,
    ) -> PyResult<String> {
        let fitted_artifact_mode = parse_fitted_artifact_mode(fitted_artifact_mode)?;
        let artifact_load_mode = parse_artifact_load_mode(artifact_load_mode)?;
        let package = self
            .outcome
            .to_portable_predictor_package(package_id, fitted_artifact_mode, artifact_load_mode)
            .map_err(py_core_error)?;
        serialize_json(&package)
    }

    /// Execute an attached PREDICT/EXPLAIN replay against the live training result.
    #[pyo3(signature = (
        request_json,
        data_envelopes_json,
        outcome_id,
        run_id,
        warnings_json = "[]",
        diagnostics_json = "{}"
    ))]
    #[allow(clippy::too_many_arguments)]
    fn replay_json(
        &self,
        _py: Python<'_>,
        request_json: &str,
        data_envelopes_json: &str,
        outcome_id: &str,
        run_id: &str,
        warnings_json: &str,
        diagnostics_json: &str,
    ) -> PyResult<String> {
        let request = TrainingReplayRequest::from_json(request_json).map_err(py_core_error)?;
        let envelopes = parse_strict_json::<BTreeMap<String, ExternalDataPlanEnvelope>>(
            data_envelopes_json,
            "training replay data envelope map",
        )?;
        for envelope in envelopes.values() {
            envelope.validate().map_err(py_core_error)?;
        }
        let warnings = parse_strict_json::<Vec<String>>(warnings_json, "training replay warnings")?;
        let diagnostics = parse_strict_json::<BTreeMap<String, serde_json::Value>>(
            diagnostics_json,
            "training replay diagnostics",
        )?;
        let run_id = RunId::new(run_id).map_err(py_core_error)?;
        let outcome_id = outcome_id.to_string();

        let mut inner_provider =
            InMemoryDataProvider::new(provider_controller_id().map_err(py_core_error)?);
        for envelope in envelopes.values().cloned() {
            inner_provider
                .register_envelope(envelope)
                .map_err(py_core_error)?;
        }

        let guard = self.lock_resources()?;
        let Some(resources) = guard.as_ref() else {
            return Err(py_core_error(dag_ml_core::DagMlError::RuntimeValidation(
                "training result is detached; attached replay requires live process-local resources"
                    .to_string(),
            )));
        };
        let outcome = execute_attached_training_replay(AttachedTrainingReplayInput {
            source: &self.outcome,
            request: &request,
            outcome_id,
            run_id,
            controllers: &resources.controllers,
            data_provider: &inner_provider,
            artifact_store: &resources.artifact_store,
            data_envelopes: &envelopes,
            warnings,
            diagnostics,
        })
        .map_err(py_core_error)?;
        serialize_json(&outcome)
    }

    /// Attach a validated native split-conformal calibration to this outcome.
    ///
    /// Every argument is a strict external JSON contract.  The core owns the
    /// calibration algorithm and validates the exact replay, relation, truth
    /// and provenance closure before it updates the signed outcome.
    #[pyo3(signature = (
        replay_json,
        binding_id,
        calibration_relations_json,
        truth_json,
        coverages_json,
        multi_target_policy_json,
        small_sample_policy_json
    ))]
    #[allow(clippy::too_many_arguments)]
    fn attach_conformal_calibration_json(
        &mut self,
        replay_json: &str,
        binding_id: &str,
        calibration_relations_json: &str,
        truth_json: &str,
        coverages_json: &str,
        multi_target_policy_json: &str,
        small_sample_policy_json: &str,
    ) -> PyResult<String> {
        let replay = parse_strict_json::<TrainingReplayOutcome>(
            replay_json,
            "conformal calibration replay outcome",
        )?;
        let relations = parse_strict_json::<SampleRelationSet>(
            calibration_relations_json,
            "conformal calibration relations",
        )?;
        let truth = parse_strict_json::<ConformalCalibrationTruth>(
            truth_json,
            "conformal calibration truth",
        )?;
        let coverages =
            parse_strict_json::<Vec<f64>>(coverages_json, "conformal calibration coverages")?;
        let multi_target_policy = parse_strict_json::<ConformalMultiTargetPolicy>(
            multi_target_policy_json,
            "conformal multi-target policy",
        )?;
        let small_sample_policy = parse_strict_json::<ConformalSmallSamplePolicy>(
            small_sample_policy_json,
            "conformal small-sample policy",
        )?;

        let calibration = calibrate_attached_training_replay_with_derived_context(
            &mut self.outcome,
            &replay,
            binding_id,
            &relations,
            truth,
            coverages,
            multi_target_policy,
            small_sample_policy,
        )
        .map_err(py_core_error)?;
        serialize_json(&calibration)
    }

    /// Stable fingerprint of the complete outcome.
    #[getter]
    fn outcome_fingerprint(&self) -> &str {
        &self.outcome.outcome_fingerprint
    }
}

impl TrainingResult {
    fn lock_resources(&self) -> PyResult<MutexGuard<'_, Option<TrainingResources>>> {
        self.resources.try_lock().map_err(|error| {
            py_core_error(dag_ml_core::DagMlError::RuntimeValidation(format!(
                "training result resources are busy or poisoned: {error}"
            )))
        })
    }
}

/// Opaque, native-owned attestation for the strict Methods terminal PREDICT
/// facade.
///
/// The class intentionally has no Python constructor and no writable fields.
/// It is created only after native terminal execution has produced a closed,
/// fingerprint-validated receipt.  Bindings may expose a read-only projection
/// of its JSON, but must not turn it into an authority-bearing mutable dict.
#[pyclass(module = "nirs4all_core._native", frozen)]
pub struct MethodsTerminalPredictionReceipt {
    json: String,
    terminal_run_id: String,
    receipt_fingerprint: String,
}

#[pymethods]
impl MethodsTerminalPredictionReceipt {
    /// Canonical closed receipt JSON. Consumers needing a mutable value must
    /// explicitly create a non-attesting snapshot from this string.
    fn json(&self) -> &str {
        &self.json
    }

    /// Derived RunContext identity used exclusively for terminal PREDICT.
    #[getter]
    fn terminal_run_id(&self) -> &str {
        &self.terminal_run_id
    }

    /// SHA-256 of the closed receipt content, excluding this field itself.
    #[getter]
    fn receipt_fingerprint(&self) -> &str {
        &self.receipt_fingerprint
    }

    /// Return a mutable JSON snapshot for display or serialization only.
    ///
    /// This is intentionally not an attesting mapping: changing the returned
    /// object cannot modify or rebind this native receipt.
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        py.import("json")?
            .getattr("loads")?
            .call1((&self.json,))
            .map(|value| value.unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "MethodsTerminalPredictionReceipt(terminal_run_id={:?}, receipt_fingerprint={:?})",
            self.terminal_run_id, self.receipt_fingerprint
        )
    }
}

/// Native-owned outcome of the strict Methods terminal facade.
///
/// This public type is deliberately a frozen PyO3 class rather than a Python
/// convenience wrapper.  Its terminal receipt therefore remains tied to the
/// native execution result; package and prediction getters create ordinary,
/// non-attesting convenience views from their retained JSON snapshots.
#[pyclass(module = "nirs4all_core._native", frozen)]
pub struct MethodsTerminalPredictionResult {
    training_result: Py<TrainingResult>,
    portable_predictor_package_json: String,
    terminal_prediction_json: String,
    terminal_receipt: Py<MethodsTerminalPredictionReceipt>,
}

#[pymethods]
impl MethodsTerminalPredictionResult {
    /// Public DAG-ML training-result view retained by this terminal outcome.
    ///
    /// The native owning result remains stored inside this frozen terminal
    /// result.  Each access creates the regular Python facade around that
    /// exact native object, so callers receive the documented ``dag_ml``
    /// surface without gaining a way to replace the terminal result's native
    /// receipt or resources.
    #[getter]
    fn training_result(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        py.import("dag_ml")?
            .getattr("TrainingResult")?
            .call1((self.training_result.clone_ref(py),))
            .map(|value| value.unbind())
    }

    /// Ordinary Python Package V2 view. It is reconstructed from JSON on each
    /// access and is not the terminal receipt's authority boundary.
    #[getter]
    fn portable_predictor_package(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        py.import("dag_ml")?
            .getattr("PortablePredictorPackage")?
            .call1((&self.portable_predictor_package_json,))
            .map(|value| value.unbind())
    }

    /// Native Package V2 JSON retained by the terminal result.
    #[getter]
    fn portable_predictor_package_json(&self) -> &str {
        &self.portable_predictor_package_json
    }

    /// Ordinary mutable prediction snapshot.  It is output data, not a
    /// sealed receipt, so callers may transform it without affecting native
    /// terminal attestation.
    #[getter]
    fn terminal_prediction(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        py.import("json")?
            .getattr("loads")?
            .call1((&self.terminal_prediction_json,))
            .map(|value| value.unbind())
    }

    /// Native serialized terminal prediction for explicit snapshot handling.
    #[getter]
    fn terminal_prediction_json(&self) -> &str {
        &self.terminal_prediction_json
    }

    /// Authoritative frozen native receipt for this exact terminal execution.
    #[getter]
    fn terminal_receipt(&self, py: Python<'_>) -> Py<MethodsTerminalPredictionReceipt> {
        self.terminal_receipt.clone_ref(py)
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let receipt = self.terminal_receipt.bind(py).borrow();
        format!(
            "MethodsTerminalPredictionResult(terminal_run_id={:?}, receipt_fingerprint={:?})",
            receipt.terminal_run_id, receipt.receipt_fingerprint
        )
    }
}

/// Execute the narrow portable Methods model training lane.
///
/// Unlike `dag_ml.execute_training_json`, this entry point does not accept a Python
/// operator callback. Every executable node must be the registered native
/// Methods PLS or Ridge controller, and numeric rows are supplied through the
/// typed `methods_inputs_json` provider. This is the public bridge for hosts
/// that want a durable N4MM Package V2 rather than a process-local sidecar.
#[pyfunction]
#[pyo3(signature = (
    request_json,
    data_envelopes_json,
    relations_json,
    training_influence_json,
    methods_inputs_json,
    methods_library_path,
    outcome_id,
    run_id,
    bundle_id,
    warnings_json = "[]",
    diagnostics_json = "{}"
))]
#[allow(clippy::too_many_arguments)]
pub fn execute_methods_training_json(
    py: Python<'_>,
    request_json: &str,
    data_envelopes_json: &str,
    relations_json: &str,
    training_influence_json: &str,
    methods_inputs_json: &str,
    methods_library_path: &str,
    outcome_id: &str,
    run_id: &str,
    bundle_id: &str,
    warnings_json: &str,
    diagnostics_json: &str,
) -> PyResult<TrainingResult> {
    let request = TrainingRequest::from_json(request_json).map_err(py_core_error)?;
    let projection = request.project().map_err(py_core_error)?;
    nirs4all::methods::validate_methods_classification_plan(&projection.plan)
        .map_err(py_core_error)?;
    let envelopes = parse_strict_json::<BTreeMap<String, ExternalDataPlanEnvelope>>(
        data_envelopes_json,
        "native Methods training data envelope map",
    )?;
    for envelope in envelopes.values() {
        envelope.validate().map_err(py_core_error)?;
    }
    let relations = parse_strict_json::<SampleRelationSet>(
        relations_json,
        "native Methods training sample relations",
    )?;
    relations.validate().map_err(py_core_error)?;
    let training_influence = parse_strict_json::<TrainingInfluenceManifest>(
        training_influence_json,
        "native Methods training influence manifest",
    )?;
    training_influence.validate().map_err(py_core_error)?;
    let warnings =
        parse_strict_json::<Vec<String>>(warnings_json, "native Methods training warnings")?;
    let diagnostics = parse_strict_json::<BTreeMap<String, serde_json::Value>>(
        diagnostics_json,
        "native Methods training diagnostics",
    )?;
    let bindings = projection
        .plan
        .node_plans
        .values()
        .flat_map(|node_plan| node_plan.data_bindings.iter().cloned())
        .collect::<Vec<DataBinding>>();
    require_native_methods_controllers(&projection.plan, "native Methods training")
        .map_err(py_core_error)?;
    let raw_inputs = parse_strict_json::<BTreeMap<String, MethodsTrainingInputJson>>(
        methods_inputs_json,
        "native Methods training input map",
    )?;
    let (inputs, operands) = prepare_inputs(raw_inputs, true, &bindings, |key| {
        envelopes
            .get(key)
            .and_then(|e| e.coordinator_relations.as_ref())
    })
    .map_err(py_core_error)?;
    let data_provider = PyMethodsPlsTrainingProvider::attested(bindings, envelopes, inputs)
        .map_err(py_core_error)?;
    let runtime =
        runtime_from_source(std::path::Path::new(methods_library_path)).map_err(py_core_error)?;
    let mut controllers = RuntimeControllerRegistry::new();
    register_methods_training_controllers(&projection, runtime, &mut controllers, operands)
        .map_err(py_core_error)?;
    let run_id = RunId::new(run_id).map_err(py_core_error)?;
    let bundle_id = BundleId::new(bundle_id).map_err(py_core_error)?;
    let resources = TrainingResources {
        artifact_store: InMemoryArtifactStore::new(),
        data_provider,
        controllers,
    };
    let outcome_id = outcome_id.to_string();
    let (outcome, resources) = py
        .detach(move || {
            let mut resources = resources;
            let outcome = execute_training(TrainingExecutionInput {
                request: &request,
                outcome_id,
                run_id,
                bundle_id,
                controllers: &resources.controllers,
                data_provider: &resources.data_provider,
                relations: &relations,
                training_influence: &training_influence,
                artifact_store: &mut resources.artifact_store,
                warnings,
                diagnostics,
            })?;
            Ok::<_, dag_ml_core::DagMlError>((outcome, resources))
        })
        .map_err(py_core_error)?;
    Ok(TrainingResult {
        outcome,
        resources: Mutex::new(Some(resources)),
    })
}

/// Execute the bounded callback-free Methods CV -> REFIT -> terminal PREDICT
/// facade.
///
/// This is intentionally *not* a convenience wrapper around
/// `run_cv_refit_predict_in_process`: that generic API requires a host Python
/// node callback.  Here the native Methods PLS controller owns every model
/// invocation, and the final X-only cohort is consumed through the
/// target-free, envelope-attested Methods provider.
///
/// Native CV necessarily computes an *ephemeral internal* OOF score to choose
/// the one candidate before REFIT.  This facade never accepts, retains, or
/// exposes an OOF lane: OOF-consuming graph edges, caches, reductions, and
/// stacking contracts are rejected before libn4m is configured.
///
/// The return value is an object rather than JSON because it deliberately
/// retains the owning [`TrainingResult`] alongside portable JSON values:
/// `{training_result, portable_predictor_package_json,
/// terminal_prediction_json, terminal_receipt}`.  The receipt is an opaque
/// native object, not a mutable decoded JSON mapping.
#[pyfunction]
#[pyo3(signature = (
    request_json,
    data_envelopes_json,
    relations_json,
    training_influence_json,
    methods_inputs_json,
    predict_envelope_json,
    predict_input_json,
    methods_library_path,
    outcome_id,
    run_id,
    bundle_id,
    package_id,
    terminal_selector_json,
    warnings_json = "[]",
    diagnostics_json = "{}"
))]
#[allow(clippy::too_many_arguments)]
pub fn execute_methods_cv_refit_terminal_predict_json(
    py: Python<'_>,
    request_json: &str,
    data_envelopes_json: &str,
    relations_json: &str,
    training_influence_json: &str,
    methods_inputs_json: &str,
    predict_envelope_json: &str,
    predict_input_json: &str,
    methods_library_path: &str,
    outcome_id: &str,
    run_id: &str,
    bundle_id: &str,
    package_id: &str,
    terminal_selector_json: &str,
    warnings_json: &str,
    diagnostics_json: &str,
) -> PyResult<Py<MethodsTerminalPredictionResult>> {
    // Validate every caller-controlled execution identity before parsing
    // data or configuring libn4m.  The terminal RunId is deliberately
    // derived and validated here as well: constructing it later would let
    // an overlong but otherwise valid CV run id reach native execution.
    let identity =
        prevalidate_strict_methods_terminal_identity(outcome_id, run_id, bundle_id, package_id)?;
    // All narrow-contract checks happen before the existing training entry
    // can configure libn4m or execute FIT_CV.  In particular, a bad V2
    // cohort or terminal port is never allowed to turn into partial CV.
    let strict = parse_strict_methods_terminal_facade_inputs(
        request_json,
        data_envelopes_json,
        relations_json,
        training_influence_json,
        methods_inputs_json,
        predict_envelope_json,
        predict_input_json,
        terminal_selector_json,
        warnings_json,
        diagnostics_json,
    )?;

    let training_result = execute_methods_training_json(
        py,
        request_json,
        data_envelopes_json,
        relations_json,
        training_influence_json,
        methods_inputs_json,
        methods_library_path,
        &identity.outcome_id,
        identity.run_id.as_str(),
        identity.bundle_id.as_str(),
        warnings_json,
        diagnostics_json,
    )?;
    let package = training_result
        .outcome
        .to_portable_predictor_package(
            &identity.package_id,
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .map_err(py_core_error)?;
    let terminal = execute_attached_methods_terminal_prediction(
        &training_result,
        &package,
        &strict.predict_envelope,
        strict.predict_dataset,
        &strict.selector,
        &identity.terminal_run_id,
    )?;
    let terminal_receipt = Py::new(
        py,
        MethodsTerminalPredictionReceipt::from_terminal(&terminal, &identity.terminal_run_id)?,
    )?;
    Py::new(
        py,
        MethodsTerminalPredictionResult {
            training_result: Py::new(py, training_result)?,
            portable_predictor_package_json: serialize_json(&package)?,
            terminal_prediction_json: serialize_json(terminal.prediction())?,
            terminal_receipt,
        },
    )
}

#[derive(Debug)]
struct StrictMethodsTerminalFacadeInputs {
    predict_envelope: ExternalDataPlanEnvelope,
    predict_dataset: NumericView,
    selector: dag_ml_core::TerminalPredictionSelector,
}

/// Caller-supplied identity material validated before any Methods runtime or
/// native data path is constructed.
#[derive(Debug)]
struct StrictMethodsTerminalIdentity {
    outcome_id: String,
    run_id: RunId,
    bundle_id: BundleId,
    package_id: String,
    terminal_run_id: RunId,
}

fn prevalidate_strict_methods_terminal_identity(
    outcome_id: &str,
    run_id: &str,
    bundle_id: &str,
    package_id: &str,
) -> PyResult<StrictMethodsTerminalIdentity> {
    let run_id = RunId::new(run_id).map_err(py_core_error)?;
    let bundle_id = BundleId::new(bundle_id).map_err(py_core_error)?;
    validate_strict_methods_terminal_identifier("outcome_id", outcome_id).map_err(py_core_error)?;
    validate_strict_methods_terminal_identifier("package_id", package_id).map_err(py_core_error)?;
    let terminal_run_id =
        RunId::new(format!("{run_id}:methods-terminal-predict")).map_err(py_core_error)?;
    Ok(StrictMethodsTerminalIdentity {
        outcome_id: outcome_id.to_string(),
        run_id,
        bundle_id,
        package_id: package_id.to_string(),
        terminal_run_id,
    })
}

fn validate_strict_methods_terminal_identifier(
    label: &str,
    value: &str,
) -> dag_ml_core::Result<()> {
    if value.is_empty()
        || value.len() > 128
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b':'))
    {
        return Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
            "strict Methods terminal {label} must be a valid DAG-ML identifier"
        )));
    }
    Ok(())
}

/// Closed wire contract for a strict Methods terminal receipt.
///
/// `dag-ml-core` deliberately keeps its terminal receipt as a one-way
/// serialization type.  The Python boundary adds the terminal RunContext
/// identity and a self-fingerprint, while retaining the core attestation
/// fields verbatim.  The explicit shape plus `deny_unknown_fields` means a
/// decoded receipt cannot silently acquire an un-attested field.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct StrictMethodsTerminalPredictionReceipt {
    schema_version: u32,
    terminal_run_id: RunId,
    bundle_id: BundleId,
    plan_id: String,
    graph_fingerprint: String,
    campaign_fingerprint: String,
    controller_fingerprint: String,
    selected_variant_id: dag_ml_core::VariantId,
    terminal_node_id: dag_ml_core::NodeId,
    terminal_port: String,
    cohort_fingerprint: String,
    refit_artifacts: Vec<dag_ml_core::RefitArtifactRecord>,
    output_fingerprint: String,
    receipt_fingerprint: String,
}

#[derive(Serialize)]
struct StrictMethodsTerminalReceiptFingerprintPayload<'a> {
    schema_version: u32,
    terminal_run_id: &'a RunId,
    bundle_id: &'a BundleId,
    plan_id: &'a str,
    graph_fingerprint: &'a str,
    campaign_fingerprint: &'a str,
    controller_fingerprint: &'a str,
    selected_variant_id: &'a dag_ml_core::VariantId,
    terminal_node_id: &'a dag_ml_core::NodeId,
    terminal_port: &'a str,
    cohort_fingerprint: &'a str,
    refit_artifacts: &'a [dag_ml_core::RefitArtifactRecord],
    output_fingerprint: &'a str,
}

impl StrictMethodsTerminalPredictionReceipt {
    fn from_terminal_execution(
        terminal: &dag_ml_core::TerminalPredictionExecution,
        terminal_run_id: &RunId,
    ) -> dag_ml_core::Result<Self> {
        let core_receipt = terminal.receipt();
        let mut receipt = Self {
            schema_version: core_receipt.schema_version(),
            terminal_run_id: terminal_run_id.clone(),
            bundle_id: core_receipt.bundle_id().clone(),
            plan_id: core_receipt.plan_id().to_string(),
            graph_fingerprint: core_receipt.graph_fingerprint().to_string(),
            campaign_fingerprint: core_receipt.campaign_fingerprint().to_string(),
            controller_fingerprint: core_receipt.controller_fingerprint().to_string(),
            selected_variant_id: core_receipt.selected_variant_id().clone(),
            terminal_node_id: core_receipt.terminal_node_id().clone(),
            terminal_port: core_receipt.terminal_port().to_string(),
            cohort_fingerprint: core_receipt.cohort_fingerprint().to_string(),
            refit_artifacts: core_receipt.refit_artifacts().to_vec(),
            output_fingerprint: core_receipt.output_fingerprint().to_string(),
            receipt_fingerprint: String::new(),
        };
        receipt.receipt_fingerprint = receipt.compute_fingerprint()?;
        receipt.validate()?;
        Ok(receipt)
    }

    fn fingerprint_payload(&self) -> StrictMethodsTerminalReceiptFingerprintPayload<'_> {
        StrictMethodsTerminalReceiptFingerprintPayload {
            schema_version: self.schema_version,
            terminal_run_id: &self.terminal_run_id,
            bundle_id: &self.bundle_id,
            plan_id: &self.plan_id,
            graph_fingerprint: &self.graph_fingerprint,
            campaign_fingerprint: &self.campaign_fingerprint,
            controller_fingerprint: &self.controller_fingerprint,
            selected_variant_id: &self.selected_variant_id,
            terminal_node_id: &self.terminal_node_id,
            terminal_port: &self.terminal_port,
            cohort_fingerprint: &self.cohort_fingerprint,
            refit_artifacts: &self.refit_artifacts,
            output_fingerprint: &self.output_fingerprint,
        }
    }

    fn compute_fingerprint(&self) -> dag_ml_core::Result<String> {
        let canonical = serde_json::to_vec(&self.fingerprint_payload()).map_err(|error| {
            dag_ml_core::DagMlError::RuntimeValidation(format!(
                "strict Methods terminal receipt cannot be canonically serialized: {error}"
            ))
        })?;
        Ok(format!("{:x}", Sha256::digest(canonical)))
    }

    fn validate(&self) -> dag_ml_core::Result<()> {
        if self.schema_version != dag_ml_core::TERMINAL_PREDICTION_RECEIPT_SCHEMA_VERSION {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
                "strict Methods terminal receipt schema V{} is unsupported",
                self.schema_version
            )));
        }
        validate_strict_methods_terminal_identifier("receipt plan_id", &self.plan_id)?;
        if !self
            .terminal_run_id
            .as_str()
            .ends_with(":methods-terminal-predict")
        {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "strict Methods terminal receipt is not bound to a terminal RunId".to_string(),
            ));
        }
        if self.terminal_port != "oof" {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "strict Methods terminal receipt selects a port other than oof".to_string(),
            ));
        }
        for (label, value) in [
            ("graph", self.graph_fingerprint.as_str()),
            ("campaign", self.campaign_fingerprint.as_str()),
            ("controller", self.controller_fingerprint.as_str()),
            ("cohort", self.cohort_fingerprint.as_str()),
            ("output", self.output_fingerprint.as_str()),
            ("receipt", self.receipt_fingerprint.as_str()),
        ] {
            validate_strict_methods_terminal_fingerprint(label, value)?;
        }
        if self.refit_artifacts.len() != 1 {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "strict Methods terminal receipt must attest exactly one REFIT artifact"
                    .to_string(),
            ));
        }
        let refit = &self.refit_artifacts[0];
        refit.validate()?;
        if refit.node_id != self.terminal_node_id {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "strict Methods terminal receipt REFIT artifact does not belong to its terminal node"
                    .to_string(),
            ));
        }
        let expected = self.compute_fingerprint()?;
        if self.receipt_fingerprint != expected {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "strict Methods terminal receipt fingerprint does not match its closed canonical content"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

fn validate_strict_methods_terminal_fingerprint(
    label: &str,
    value: &str,
) -> dag_ml_core::Result<()> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
            "strict Methods terminal receipt {label} fingerprint must be 64 lowercase hexadecimal characters"
        )));
    }
    Ok(())
}

fn parse_strict_methods_terminal_receipt_json(
    json: &str,
) -> dag_ml_core::Result<StrictMethodsTerminalPredictionReceipt> {
    let original = serde_json::from_str::<serde_json::Value>(json).map_err(|error| {
        dag_ml_core::DagMlError::RuntimeValidation(format!(
            "strict Methods terminal receipt is not valid JSON: {error}"
        ))
    })?;
    let receipt =
        serde_json::from_value::<StrictMethodsTerminalPredictionReceipt>(original.clone())
            .map_err(|error| {
                dag_ml_core::DagMlError::RuntimeValidation(format!(
                    "strict Methods terminal receipt violates its closed schema: {error}"
                ))
            })?;
    receipt.validate()?;
    let canonical = serde_json::to_value(&receipt).map_err(|error| {
        dag_ml_core::DagMlError::RuntimeValidation(format!(
            "strict Methods terminal receipt cannot be reserialized: {error}"
        ))
    })?;
    if canonical != original {
        return Err(dag_ml_core::DagMlError::RuntimeValidation(
            "strict Methods terminal receipt contains non-canonical or unknown content".to_string(),
        ));
    }
    Ok(receipt)
}

impl MethodsTerminalPredictionReceipt {
    fn from_terminal(
        terminal: &dag_ml_core::TerminalPredictionExecution,
        terminal_run_id: &RunId,
    ) -> PyResult<Self> {
        let receipt = StrictMethodsTerminalPredictionReceipt::from_terminal_execution(
            terminal,
            terminal_run_id,
        )
        .map_err(py_core_error)?;
        let json = serialize_json(&receipt)?;
        let receipt = parse_strict_methods_terminal_receipt_json(&json).map_err(py_core_error)?;
        Ok(Self {
            terminal_run_id: receipt.terminal_run_id.to_string(),
            receipt_fingerprint: receipt.receipt_fingerprint,
            json,
        })
    }
}

/// Parse and refuse every unsupported strict-facade feature before native
/// model work.  This is deliberately structural rather than a best-effort
/// "PLS-like" recognition: accepting a transform, variant generator, HPO
/// descriptor, group relation, opaque metadata, or OOF dependency would
/// weaken the bounded callback-free integration contract.
#[allow(clippy::too_many_arguments)]
fn parse_strict_methods_terminal_facade_inputs(
    request_json: &str,
    data_envelopes_json: &str,
    relations_json: &str,
    training_influence_json: &str,
    methods_inputs_json: &str,
    predict_envelope_json: &str,
    predict_input_json: &str,
    terminal_selector_json: &str,
    warnings_json: &str,
    diagnostics_json: &str,
) -> PyResult<StrictMethodsTerminalFacadeInputs> {
    let request = TrainingRequest::from_json(request_json).map_err(py_core_error)?;
    let projection = request.project().map_err(py_core_error)?;
    nirs4all::methods::validate_methods_classification_plan(&projection.plan)
        .map_err(py_core_error)?;
    let training_envelopes = parse_strict_json::<BTreeMap<String, ExternalDataPlanEnvelope>>(
        data_envelopes_json,
        "strict Methods training data envelope map",
    )?;
    for envelope in training_envelopes.values() {
        envelope.validate().map_err(py_core_error)?;
    }
    let relations = parse_strict_json::<SampleRelationSet>(
        relations_json,
        "strict Methods training sample relations",
    )?;
    relations.validate().map_err(py_core_error)?;
    let training_influence = parse_strict_json::<TrainingInfluenceManifest>(
        training_influence_json,
        "strict Methods training influence manifest",
    )?;
    training_influence.validate().map_err(py_core_error)?;
    let raw_training_inputs = parse_strict_json::<BTreeMap<String, MethodsTrainingInputJson>>(
        methods_inputs_json,
        "strict Methods training input map",
    )?;
    let training_inputs = raw_training_inputs
        .into_iter()
        .map(|(key, input)| Ok((key, methods_dataset_from_json(input, true)?)))
        .collect::<dag_ml_core::Result<BTreeMap<_, _>>>()
        .map_err(py_core_error)?;
    let predict_envelope = parse_strict_json::<ExternalDataPlanEnvelope>(
        predict_envelope_json,
        "strict Methods terminal PREDICT envelope",
    )?;
    predict_envelope.validate().map_err(py_core_error)?;
    let predict_input = parse_strict_json::<MethodsPredictInputJson>(
        predict_input_json,
        "strict Methods terminal PREDICT input",
    )?;
    let predict_dataset =
        methods_predict_dataset_from_json(predict_input).map_err(py_core_error)?;
    let selector = parse_strict_json::<dag_ml_core::TerminalPredictionSelector>(
        terminal_selector_json,
        "strict Methods terminal prediction selector",
    )?;
    let warnings =
        parse_strict_json::<Vec<String>>(warnings_json, "strict Methods terminal warnings")?;
    let diagnostics = parse_strict_json::<BTreeMap<String, serde_json::Value>>(
        diagnostics_json,
        "strict Methods terminal diagnostics",
    )?;

    validate_strict_methods_terminal_facade_contract(
        &request,
        &projection,
        &training_envelopes,
        &relations,
        &training_influence,
        &training_inputs,
        &predict_envelope,
        &predict_dataset,
        &selector,
        &warnings,
        &diagnostics,
    )
    .map_err(py_core_error)?;
    Ok(StrictMethodsTerminalFacadeInputs {
        predict_envelope,
        predict_dataset,
        selector,
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_strict_methods_terminal_facade_contract(
    request: &TrainingRequest,
    projection: &dag_ml_core::TrainingContractProjection,
    training_envelopes: &BTreeMap<String, ExternalDataPlanEnvelope>,
    relations: &SampleRelationSet,
    training_influence: &TrainingInfluenceManifest,
    training_inputs: &BTreeMap<String, NumericView>,
    predict_envelope: &ExternalDataPlanEnvelope,
    predict_dataset: &NumericView,
    selector: &dag_ml_core::TerminalPredictionSelector,
    warnings: &[String],
    diagnostics: &BTreeMap<String, serde_json::Value>,
) -> dag_ml_core::Result<()> {
    use dag_ml_core::{
        AggregationMethod, AggregationWeights, ArtifactPolicy, AugmentationScope,
        ControllerCapability, ControllerFitScope, CvArtifactRetention, DataRequestPartition,
        EntityUnitLevel, EvaluationScope, FeatureSelectionScope, FittedArtifactMode,
        GenerationStrategy, Granularity, Phase, PredictionCacheRetention, PredictionKind,
        PredictionLevel, RefitStrategy, RngPolicy, SplitUnit, TrainingSchedulerKind,
    };

    let refuse = |detail: &str| {
        dag_ml_core::DagMlError::RuntimeValidation(format!(
            "strict Methods CV/REFIT/terminal-PREDICT facade refuses {detail}"
        ))
    };

    if !warnings.is_empty() || !diagnostics.is_empty() {
        return Err(refuse("warnings or diagnostics metadata"));
    }

    if !request.parameter_patches.is_empty()
        || !request.patch_policies.is_empty()
        || !request.influence_requirements.is_empty()
        || !request.training_losses.is_empty()
    {
        return Err(refuse(
            "parameter patches, training-loss roles, or controller influence extensions",
        ));
    }
    if !request.graph.metadata.is_empty() || !request.campaign.metadata.is_empty() {
        return Err(refuse("graph or campaign metadata"));
    }
    if request.graph.nodes.len() != 1 || !request.graph.edges.is_empty() {
        return Err(refuse("transforms, joins, generators, or graph edges"));
    }
    let graph_node = &request.graph.nodes[0];
    if graph_node.kind != dag_ml_core::NodeKind::Model
        || !graph_node.metadata.is_empty()
        || graph_node.seed_label.is_some()
        || !operator_is_strict_pls(graph_node.operator.as_ref())
    {
        return Err(refuse(
            "a non-PLS model node, node metadata, or a seeded model variant",
        ));
    }
    if graph_node.ports.inputs.len() != 1
        || graph_node.ports.inputs[0].name != "x"
        || graph_node.ports.inputs[0].kind != dag_ml_core::PortKind::Data
        || graph_node.ports.outputs.len() != 1
        || graph_node.ports.outputs[0].name != "oof"
        || graph_node.ports.outputs[0].kind != dag_ml_core::PortKind::Prediction
    {
        return Err(refuse("a model port layout other than x -> oof prediction"));
    }
    nirs4all::methods::validate_methods_pls_node_params(&graph_node.params)
        .map_err(|_| refuse("parameters outside native PLS or exact SNV -> SG smooth -> PLS"))?;

    if projection.plan.node_plans.len() != 1
        || projection.plan.controller_manifests.len() != 1
        || projection.plan.variants.len() != 1
        || projection.plan.graph_plan.topological_order != vec![graph_node.id.clone()]
    {
        return Err(refuse(
            "multiple executable nodes, controller alternatives, or generated variants",
        ));
    }
    let node_plan = projection
        .plan
        .node_plans
        .get(&graph_node.id)
        .ok_or_else(|| refuse("a graph node absent from its effective plan"))?;
    if node_plan.controller_id.as_str() != nirs4all::methods::METHODS_PLS_CONTROLLER_ID
        || node_plan.kind != dag_ml_core::NodeKind::Model
        || node_plan.fit_scope != ControllerFitScope::FoldTrain
        || node_plan.rng_policy != RngPolicy::UsesCoreSeed
        || node_plan.artifact_policy != ArtifactPolicy::Serializable
        || node_plan.inner_cv.is_some()
        || !node_plan.input_nodes.is_empty()
        || !node_plan.output_nodes.is_empty()
        || !node_plan.training_losses.is_empty()
        || node_plan.params != graph_node.params
    {
        return Err(refuse(
            "a non-native-PLS execution plan, nested CV, or graph dependency",
        ));
    }
    let expected_phases = BTreeSet::from([Phase::FitCv, Phase::Refit, Phase::Predict]);
    let expected_capabilities = BTreeSet::from([
        ControllerCapability::Deterministic,
        ControllerCapability::ThreadSafe,
        ControllerCapability::ProcessSafe,
        ControllerCapability::UsesCoreRng,
        ControllerCapability::EmitsPredictions,
        ControllerCapability::EmitsArtifacts,
        ControllerCapability::Stateful,
    ]);
    if node_plan.supported_phases != expected_phases
        || node_plan.controller_capabilities != expected_capabilities
    {
        return Err(refuse(
            "a callback/GIL, OOF-consumption, HPO, generator, aggregation, or other non-PLS controller capability",
        ));
    }
    if node_plan.data_bindings.len() != 1 || node_plan.shape_plan.is_none() {
        return Err(refuse(
            "multiple data bindings or a missing native PLS shape plan",
        ));
    }
    let binding = &node_plan.data_bindings[0];
    if binding.node_id != graph_node.id
        || binding.input_name != "x"
        || !binding.metadata.is_empty()
        || binding.view_policy.fit_partition != DataRequestPartition::FoldTrain
        || binding.view_policy.predict_partition != DataRequestPartition::FoldValidation
        || binding.view_policy.include_augmented_train
        || binding.view_policy.include_augmented_validation
        || binding.view_policy.include_excluded
        || !binding.view_policy.require_sample_ids
        || !binding.view_policy.unsafe_flags.is_empty()
    {
        return Err(refuse(
            "binding metadata, augmentation, or a non-explicit-ID data-view policy",
        ));
    }
    let shape = node_plan.shape_plan.as_ref().expect("checked above");
    if shape.input_granularity != Granularity::Sample
        || shape.target_granularity != Granularity::Sample
        || shape.fit_rows != dag_ml_core::FitBoundary::FoldTrain
        || shape.predict_rows != dag_ml_core::FitBoundary::FoldValidation
        || shape.augmentation_policy.sample_scope != AugmentationScope::None
        || shape.augmentation_policy.feature_scope != AugmentationScope::None
        || !shape.augmentation_policy.unsafe_flags.is_empty()
        || shape.selection_policy.scope != FeatureSelectionScope::None
        || shape.selection_policy.allow_schema_mismatch_on_join
    {
        return Err(refuse(
            "shape transforms, augmentation, or feature selection",
        ));
    }

    let campaign = &projection.plan.campaign;
    if campaign.generation.strategy != GenerationStrategy::None
        || !campaign.generation.dimensions.is_empty()
        || !campaign.generation.constraints.is_empty()
        || !matches!(campaign.generation.max_variants, None | Some(1))
        || !campaign.branch_view_plans.is_empty()
        || campaign.inner_cv.is_some()
        || !campaign.metadata.is_empty()
        || campaign.data_bindings.len() != 1
        || campaign.shape_plans.len() != 1
        || campaign.leakage_policy.split_unit != SplitUnit::Sample
        || !campaign.leakage_policy.forbid_origin_cross_fold
        || campaign
            .leakage_policy
            .allow_observation_split_with_shared_target
        || campaign.leakage_policy.require_group_ids
        || !campaign.leakage_policy.unsafe_flags.is_empty()
        || campaign.aggregation_policy.aggregation_level != PredictionLevel::Sample
        || campaign.aggregation_policy.selection_metric_level != PredictionLevel::Sample
        || campaign.aggregation_policy.method != AggregationMethod::Mean
        || campaign.aggregation_policy.weights != AggregationWeights::None
        || campaign.aggregation_policy.custom_controller.is_some()
    {
        return Err(refuse(
            "generators, HPO, branch views, groups, metadata, or non-sample aggregation",
        ));
    }
    let split = campaign
        .split_invocation
        .as_ref()
        .ok_or_else(|| refuse("a missing explicit KFold invocation"))?;
    let fold_set = split
        .fold_set
        .as_ref()
        .ok_or_else(|| refuse("a missing explicit KFold fold set"))?;
    if split.controller_id.is_some()
        || split.leakage_policy.split_unit != SplitUnit::Sample
        || !split.leakage_policy.forbid_origin_cross_fold
        || split
            .leakage_policy
            .allow_observation_split_with_shared_target
        || split.leakage_policy.require_group_ids
        || !split.leakage_policy.unsafe_flags.is_empty()
        || split.params.get("kind").and_then(serde_json::Value::as_str) != Some("kfold")
        || split
            .params
            .get("shuffle")
            .and_then(serde_json::Value::as_bool)
            != Some(false)
        || split
            .params
            .get("n_splits")
            .and_then(serde_json::Value::as_u64)
            != Some(fold_set.folds.len() as u64)
        || split.params.len() != 3
        || !fold_set.sample_groups.is_empty()
        || fold_set.partition_mode != dag_ml_core::FoldPartitionMode::Partition
        || fold_set.folds.iter().any(|fold| !fold.metadata.is_empty())
    {
        return Err(refuse(
            "a non-KFold/no-shuffle split, groups, or fold metadata",
        ));
    }

    if !request.options.refit
        || request.options.refit_strategy != Some(RefitStrategy::RefitOne)
        || request.options.outputs.len() != 1
        // CV still computes its own ephemeral OOF scores.  This excludes any
        // caller-supplied, retained, reduced, or stack-consumed OOF lane while
        // requiring the native runtime's one supported selection scope.
        || request.options.selection.required_metric_level != Some(PredictionLevel::Sample)
        || request.options.selection.evaluation_scope != Some(EvaluationScope::Oof)
        || !request.options.selection.require_finite
        || request.options.selection.stacking_fit_contract.is_some()
        || request.options.selection.refit_slot_plan.is_some()
        || request.options.selection.reduction_id.is_some()
        || request.options.scheduler.kind != TrainingSchedulerKind::Sequential
        || request.options.scheduler.backend.is_some()
        || request.options.scheduler.workers != 1
        || !request.options.resources.gpu_devices.is_empty()
        || request.options.artifacts.cv_artifacts != CvArtifactRetention::Discard
        || request.options.artifacts.prediction_caches != PredictionCacheRetention::Discard
        || request.options.artifacts.fitted_artifacts != FittedArtifactMode::PortableRequired
    {
        return Err(refuse(
            "non-refit-one options, non-internal-OOF selection, scheduler extensions, GPU resources, or retained OOF caches",
        ));
    }
    let output = projection
        .outputs
        .first()
        .ok_or_else(|| refuse("a missing output"))?;
    if selector.node_id != graph_node.id
        || selector.port != "oof"
        || output.node_id != graph_node.id
        || output.port_name != "oof"
        || output.prediction_level != PredictionLevel::Sample
        || output.unit_level != Some(EntityUnitLevel::PhysicalSample)
        || output.prediction_kind != PredictionKind::RegressionPoint
        || output.target_names.len() != 1
        || output.target_units.len() != 1
        || output.class_labels != vec![Vec::<String>::new()]
        || output.target_space != "raw"
    {
        return Err(refuse(
            "a terminal port other than model.oof or a non-sample numeric single-target output",
        ));
    }
    if request.options.selection_output_id != output.output_id {
        return Err(refuse(
            "a selection output different from the terminal PLS output",
        ));
    }

    let binding_key =
        dag_ml_core::data_binding_requirement_key(&binding.node_id, &binding.input_name);
    if training_envelopes.len() != 1 || training_inputs.len() != 1 {
        return Err(refuse("more than one raw training array binding"));
    }
    let training_envelope = training_envelopes
        .get(&binding_key)
        .ok_or_else(|| refuse("a training envelope that does not exactly cover model.x"))?;
    let training_dataset = training_inputs
        .get(&binding_key)
        .ok_or_else(|| refuse("a training raw-array map that does not exactly cover model.x"))?;
    if training_envelope.schema_version
        != dag_ml_core::EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION_V1
        || training_envelope.predict_cohort.is_some()
        || training_envelope.coordinator_relations.as_ref() != Some(relations)
        || training_dataset.sample_ids != fold_set.sample_ids
        || training_dataset.target_names != output.target_names
        || training_dataset
            .y
            .as_ref()
            .is_none_or(|target| target.cols != 1)
    {
        return Err(refuse("a non-V1 target-bound raw training cohort, non-explicit training IDs, or multiple targets"));
    }
    if training_dataset.x.cols != predict_dataset.x.cols {
        return Err(refuse(
            "train/PREDICT X feature-width compatibility before native execution",
        ));
    }
    dag_ml_core::validate_data_binding_envelope(binding, training_envelope)?;
    training_influence.validate_for_projection(projection, request, relations)?;
    let strict_raw_relation = |record: &dag_ml_core::SampleRelation| {
        record.unit_level == EntityUnitLevel::Observation
            && record.unit_id.is_none()
            && record.source_id.is_none()
            && record.rep_id.is_none()
            && record.target_id.is_none()
            && record.group_id.is_none()
            && record.origin_sample_id.is_none()
            && record.derived_unit_id.is_none()
            && record.component_observation_ids.is_empty()
            && record.sample_influence_weight.is_none()
            && record.quality_flag.is_none()
            && !record.is_augmented
            && !record.excluded
            && record.metadata.is_empty()
            && record.tags.is_empty()
    };
    let relation_sample_ids = relations
        .records
        .iter()
        .map(|record| record.sample_id.clone())
        .collect::<BTreeSet<_>>();
    if relations.records.len() != fold_set.sample_ids.len()
        || relation_sample_ids != fold_set.sample_ids.iter().cloned().collect()
        || relations
            .records
            .iter()
            .any(|record| !strict_raw_relation(record))
        || training_influence
            .entries
            .iter()
            .any(|entry| !entry.group_ids.is_empty() || !entry.origin_sample_ids.is_empty())
    {
        return Err(refuse(
            "non-raw relations, groups, metadata, augmentation, exclusions, or weighted training influence",
        ));
    }

    let cohort = dag_ml_core::require_terminal_predict_cohort(predict_envelope)?;
    if cohort.role != dag_ml_core::PredictCohortRole::Inference
        || cohort.target_content_fingerprint.is_some()
        || predict_envelope.target_content_fingerprint.is_some()
        || predict_envelope.coordinator_relations.as_ref() != Some(relations)
        || cohort.target_names != output.target_names
        || predict_dataset.target_names != output.target_names
        || predict_dataset.sample_ids != cohort.physical_sample_ids
        || predict_dataset.y.is_some()
    {
        return Err(refuse("a target-bearing or non-inference PREDICT cohort, non-matching IDs, or multiple targets"));
    }
    if cohort.origin_sample_ids != cohort.physical_sample_ids
        || cohort.relations.records.len() != cohort.physical_sample_ids.len()
        || cohort
            .relations
            .records
            .iter()
            .any(|record| !strict_raw_relation(record))
    {
        return Err(refuse(
            "PREDICT cohort relation metadata, groups, origins, or augmented rows",
        ));
    }
    let actual_predict_fingerprint =
        dag_ml_core::numeric_predict_feature_content_fingerprint(&predict_dataset.x)?;
    if predict_envelope.data_content_fingerprint.as_deref()
        != Some(actual_predict_fingerprint.as_str())
        || cohort.data_content_fingerprint != actual_predict_fingerprint
    {
        return Err(refuse(
            "a PREDICT raw-array content fingerprint that is not exact",
        ));
    }

    dag_ml_core::validate_terminal_prediction_preflight(
        &projection.plan,
        predict_envelope,
        selector,
    )?;
    Ok(())
}

fn operator_is_strict_pls(operator: Option<&serde_json::Value>) -> bool {
    let Some(operator) = operator else {
        return false;
    };
    let label = operator.as_str().map(str::to_string).or_else(|| {
        operator
            .as_object()
            .and_then(|value| value.get("type").or_else(|| value.get("class")))
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
    });
    matches!(label.as_deref(), Some("PLS") | Some("PLSRegression"))
}

fn methods_predict_dataset_from_json(
    input: MethodsPredictInputJson,
) -> dag_ml_core::Result<NumericView> {
    methods_dataset_from_json(
        MethodsTrainingInputJson {
            sample_ids: input.sample_ids,
            x: input.x,
            y: None,
            operands: None,
            matrices: None,
            y_validity_masks: None,
            target_names: input.target_names,
        },
        false,
    )
}

/// Reuse the live native controller registry retained by [`TrainingResult`].
/// No model, node, or artifact callback crosses Python here: the Package V2's
/// captured N4MM bytes are hydrated into an invocation-local native handle
/// before `execute_terminal_prediction` invokes the native controller.
fn execute_attached_methods_terminal_prediction(
    training_result: &TrainingResult,
    package: &PortablePredictorPackage,
    predict_envelope: &ExternalDataPlanEnvelope,
    predict_dataset: NumericView,
    selector: &dag_ml_core::TerminalPredictionSelector,
    terminal_run_id: &RunId,
) -> PyResult<dag_ml_core::TerminalPredictionExecution> {
    let bindings = package
        .effective_plan
        .node_plans
        .values()
        .flat_map(|node_plan| node_plan.data_bindings.iter().cloned())
        .collect::<Vec<_>>();
    let [binding] = bindings.as_slice() else {
        return Err(py_core_error(dag_ml_core::DagMlError::RuntimeValidation(
            "strict Methods terminal PREDICT requires exactly one effective data binding"
                .to_string(),
        )));
    };
    let binding_key =
        dag_ml_core::data_binding_requirement_key(&binding.node_id, &binding.input_name);
    let data_content_fingerprint =
        dag_ml_core::numeric_predict_feature_content_fingerprint(&predict_dataset.x)
            .map_err(py_core_error)?;
    let provider = dag_ml_core::NumericPredictDataProvider::new(
        provider_controller_id().map_err(py_core_error)?,
        bindings,
        BTreeMap::from([(binding_key.clone(), predict_envelope.clone())]),
        BTreeMap::from([(
            binding_key,
            dag_ml_core::NumericPredictInput {
                data_content_profile: dag_ml_core::NUMERIC_PREDICT_CONTENT_PROFILE.to_string(),
                data_content_fingerprint,
                dataset: predict_dataset,
            },
        )]),
    )
    .map_err(py_core_error)?;
    let mut context = dag_ml_core::RunContext::new(
        terminal_run_id.clone(),
        package.effective_plan.campaign.root_seed,
    );

    let guard = training_result.lock_resources()?;
    let Some(resources) = guard.as_ref() else {
        return Err(py_core_error(dag_ml_core::DagMlError::RuntimeValidation(
            "strict Methods terminal PREDICT requires an attached TrainingResult".to_string(),
        )));
    };
    let artifact_store =
        MethodsBundlePayloadArtifactStore::new(&package.execution_bundle, &resources.controllers);
    let execution = dag_ml_core::execute_terminal_prediction(
        dag_ml_core::TerminalPredictionReplay {
            plan: &package.effective_plan,
            bundle: &package.execution_bundle,
            envelope: predict_envelope,
            selector,
            controllers: &resources.controllers,
            data_provider: &provider,
            artifact_store: &artifact_store,
        },
        &mut context,
    );
    finish_methods_bundle_payload_terminal(execution, &artifact_store).map_err(py_core_error)
}

/// Native-only adapter for the terminal replay.  `TrainingResources` still
/// owns ordinary in-memory REFIT handles for generic attached replay, but a
/// portable Methods PREDICT must never consume those handles.  It instead
/// hydrates the exact N4MM bytes captured in the Package V2 bundle into a
/// fresh, one-shot handle owned by the registered native controller.
struct MethodsBundlePayloadArtifactStore<'a> {
    bundle: &'a ExecutionBundle,
    controllers: &'a RuntimeControllerRegistry,
    hydrated_handles: Mutex<Vec<(dag_ml_core::ControllerId, HandleRef)>>,
}

impl<'a> MethodsBundlePayloadArtifactStore<'a> {
    fn new(bundle: &'a ExecutionBundle, controllers: &'a RuntimeControllerRegistry) -> Self {
        Self {
            bundle,
            controllers,
            hydrated_handles: Mutex::new(Vec::new()),
        }
    }

    fn release_hydrated_handles(&self) -> dag_ml_core::Result<()> {
        let handles = {
            let mut handles = self.hydrated_handles.lock().map_err(|_| {
                dag_ml_core::DagMlError::RuntimeValidation(
                    "strict Methods terminal hydrated-handle registry lock poisoned".to_string(),
                )
            })?;
            std::mem::take(&mut *handles)
        };
        let mut failures = Vec::new();
        for (controller_id, handle) in handles.into_iter().rev() {
            let release = self
                .controllers
                .get(&controller_id)
                .ok_or_else(|| {
                    dag_ml_core::DagMlError::RuntimeValidation(format!(
                        "strict Methods terminal hydrated artifact owner `{controller_id}` is no longer registered"
                    ))
                })
                .and_then(|controller| controller.release_hydrated_artifact_payload(&handle));
            if let Err(error) = release {
                failures.push(error.to_string());
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
                "strict Methods terminal failed to release hydrated artifact handles: {}",
                failures.join("; ")
            )))
        }
    }
}

impl RuntimeArtifactStore for MethodsBundlePayloadArtifactStore<'_> {
    fn materialize(
        &self,
        request: &ArtifactMaterializationRequest,
    ) -> dag_ml_core::Result<HandleRef> {
        let Some(payload) = self.bundle.raw_artifact_payloads.get(&request.artifact.id) else {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
                "strict Methods terminal Package V2 bundle `{}` has no raw N4MM payload for refit artifact `{}`",
                self.bundle.bundle_id, request.artifact.id
            )));
        };
        let controller = self.controllers.get(&request.controller_id).ok_or_else(|| {
            dag_ml_core::DagMlError::RuntimeValidation(format!(
                "strict Methods terminal bundle `{}` has no registered controller `{}` to hydrate raw artifact `{}`",
                self.bundle.bundle_id, request.controller_id, request.artifact.id
            ))
        })?;
        let handle = controller.hydrate_artifact_payload(request, payload)?;
        self.hydrated_handles
            .lock()
            .map_err(|_| {
                dag_ml_core::DagMlError::RuntimeValidation(
                    "strict Methods terminal hydrated-handle registry lock poisoned".to_string(),
                )
            })?
            .push((request.controller_id.clone(), handle.clone()));
        Ok(handle)
    }
}

fn finish_methods_bundle_payload_terminal<T>(
    execution: dag_ml_core::Result<T>,
    artifact_store: &MethodsBundlePayloadArtifactStore<'_>,
) -> dag_ml_core::Result<T> {
    let cleanup = artifact_store.release_hydrated_handles();
    match (execution, cleanup) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), Ok(())) => Err(error),
        (Ok(_), Err(cleanup_error)) => Err(cleanup_error),
        (Err(error), Err(cleanup_error)) => {
            Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
                "{error}; strict Methods terminal hydration cleanup also failed: {cleanup_error}"
            )))
        }
    }
}

/// Execute one fresh, target-bound full refit from a portable Methods Package
/// V2 and return its durable Package V3 child.
///
/// This is deliberately not a replay: the caller supplies a newly signed
/// training request, its relation/influence evidence, and full target cohort
/// inputs.  The core derives the only accepted recipe from the V2 parent,
/// runs exactly `REFIT` for its selected variant, and writes the V3 child from
/// the fresh execution evidence.  No source score, cache, artifact handle, or
/// training cohort is reused.
#[pyfunction]
#[pyo3(signature = (
    source_package_json,
    target_request_json,
    data_envelopes_json,
    relations_json,
    training_influence_json,
    methods_inputs_json,
    methods_library_path,
    recipe_id,
    package_id,
    outcome_id,
    run_id,
    bundle_id
))]
#[allow(clippy::too_many_arguments)]
pub fn execute_methods_portable_full_refit_json(
    py: Python<'_>,
    source_package_json: &str,
    target_request_json: &str,
    data_envelopes_json: &str,
    relations_json: &str,
    training_influence_json: &str,
    methods_inputs_json: &str,
    methods_library_path: &str,
    recipe_id: &str,
    package_id: &str,
    outcome_id: &str,
    run_id: &str,
    bundle_id: &str,
) -> PyResult<String> {
    let source_package = nirs4all::methods::read_methods_predictor_package(source_package_json)
        .map_err(py_core_error)?;
    let recipe = PortableRefitRecipe::derive_from_package(&source_package, recipe_id)
        .map_err(py_core_error)?;
    let target_request = TrainingRequest::from_json(target_request_json).map_err(py_core_error)?;
    let projection = target_request.project().map_err(py_core_error)?;
    nirs4all::methods::validate_methods_classification_plan(&projection.plan)
        .map_err(py_core_error)?;
    let envelopes = parse_strict_json::<BTreeMap<String, ExternalDataPlanEnvelope>>(
        data_envelopes_json,
        "native Methods full refit data envelope map",
    )?;
    for envelope in envelopes.values() {
        envelope.validate().map_err(py_core_error)?;
    }
    let relations = parse_strict_json::<SampleRelationSet>(
        relations_json,
        "native Methods full refit sample relations",
    )?;
    relations.validate().map_err(py_core_error)?;
    let training_influence = parse_strict_json::<TrainingInfluenceManifest>(
        training_influence_json,
        "native Methods full refit influence manifest",
    )?;
    training_influence
        .validate_for_projection(&projection, &target_request, &relations)
        .map_err(py_core_error)?;
    // The parent package owns the selected topology and parameter values;
    // the fresh request contributes only its independently attested data
    // bindings/fold universe. DAG-ML derives the exact combined plan before
    // any provider object is constructed.
    let target_plan =
        derive_portable_full_refit_target_plan(&recipe, &source_package, &target_request)
            .map_err(py_core_error)?;
    let bindings = target_plan
        .node_plans
        .values()
        .flat_map(|node_plan| node_plan.data_bindings.iter().cloned())
        .collect::<Vec<DataBinding>>();
    require_native_methods_controllers(&source_package.effective_plan, "native Methods full refit")
        .map_err(py_core_error)?;
    let raw_inputs = parse_strict_json::<BTreeMap<String, MethodsTrainingInputJson>>(
        methods_inputs_json,
        "native Methods full refit input map",
    )?;
    let (inputs, operands) = prepare_inputs(raw_inputs, true, &bindings, |key| {
        envelopes
            .get(key)
            .and_then(|e| e.coordinator_relations.as_ref())
    })
    .map_err(py_core_error)?;
    let data_provider = PyMethodsPlsTrainingProvider::attested(bindings, envelopes, inputs)
        .map_err(py_core_error)?;
    let runtime =
        runtime_from_source(std::path::Path::new(methods_library_path)).map_err(py_core_error)?;
    let mut controllers = RuntimeControllerRegistry::new();
    nirs4all::methods::register_methods_with_operands(&mut controllers, runtime, operands)
        .map_err(py_core_error)?;
    let run_id = RunId::new(run_id).map_err(py_core_error)?;
    let bundle_id = BundleId::new(bundle_id).map_err(py_core_error)?;
    let package_id = package_id.to_string();
    let outcome_id = outcome_id.to_string();

    let package = py
        .detach(move || {
            let execution = execute_portable_full_refit(PortableFullRefitExecutionInput {
                recipe: &recipe,
                source_package: &source_package,
                target_plan: &target_plan,
                target_training_request: &target_request,
                target_training_request_fingerprint: target_request.request_fingerprint.clone(),
                target_data_identities: &target_request.data_identities,
                target_training_influence: &training_influence,
                run_id,
                controllers: &controllers,
                data_provider: &data_provider,
            })?;
            build_portable_refit_package_v3(PortableRefitPackageV3BuildInput {
                package_id,
                outcome_id,
                bundle_id,
                recipe: &recipe,
                source_package: &source_package,
                target_plan: &target_plan,
                target_training_request: &target_request,
                target_data_identities: &target_request.data_identities,
                target_training_influence: &training_influence,
                execution: &execution,
            })
        })
        .map_err(py_core_error)?;
    serialize_json(&package)
}

/// Register the native Methods controllers (PLS, Ridge and the n4m role
/// estimators) and, when attested by the campaign, its controller-owned
/// Methods HPO companion.  The scheduler creates the thread-affine optimizer
/// session later from the complete training context; this binding only
/// establishes the exact controller identities before any operation can reach
/// the provider.
fn register_methods_training_controllers(
    projection: &dag_ml_core::TrainingContractProjection,
    runtime: nirs4all::methods::MethodsRuntime,
    controllers: &mut RuntimeControllerRegistry,
    operands: nirs4all::methods::MethodsOperandBindings,
) -> dag_ml_core::Result<()> {
    match methods_hpo_controller_id(&projection.plan.campaign.metadata)? {
        Some(hpo_controller_id) => nirs4all::methods::register_methods_runtime_with_operands(
            controllers,
            hpo_controller_id,
            runtime,
            operands,
        ),
        None => nirs4all::methods::register_methods_with_operands(controllers, runtime, operands),
    }
}

/// Refuse a plan with any executable node outside the callback-free native
/// Methods controllers: host controller fallback is forbidden in these lanes.
pub(crate) fn require_native_methods_controllers(
    plan: &dag_ml_core::ExecutionPlan,
    lane: &str,
) -> dag_ml_core::Result<()> {
    let native = nirs4all::methods::methods_native_controller_ids();
    match plan
        .node_plans
        .values()
        .find(|node_plan| !native.contains(&node_plan.controller_id))
    {
        Some(node_plan) => Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
            "{lane} requires every executable node to use a native Methods controller ({}); node `{}` uses `{}` and host controller fallback is forbidden",
            native
                .iter()
                .map(|id| id.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            node_plan.node_id,
            node_plan.controller_id
        ))),
        None => Ok(()),
    }
}

/// Extract only the controller identity that must be registered locally.
/// Generic descriptor structure remains owned by `dag-ml-core` training
/// preflight; accepting a partial descriptor here would otherwise turn a
/// malformed request into an unrelated missing-controller error.
fn methods_hpo_controller_id(
    metadata: &BTreeMap<String, serde_json::Value>,
) -> dag_ml_core::Result<Option<dag_ml_core::ControllerId>> {
    let Some(value) = metadata.get("native_hpo_operation") else {
        return Ok(None);
    };
    let controller_id = value
        .as_object()
        .and_then(|descriptor| descriptor.get("study"))
        .and_then(serde_json::Value::as_object)
        .and_then(|study| study.get("controller_id"))
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            dag_ml_core::DagMlError::RuntimeValidation(
                "native Methods HPO descriptor must declare study.controller_id before controller registration"
                    .to_string(),
            )
        })?;
    dag_ml_core::ControllerId::new(controller_id)
        .map(Some)
        .map_err(|error| {
            dag_ml_core::DagMlError::RuntimeValidation(format!(
                "native Methods HPO descriptor controller id is invalid: {error}"
            ))
        })
}

pub(crate) fn methods_dataset_from_json(
    input: MethodsTrainingInputJson,
    require_targets: bool,
) -> dag_ml_core::Result<NumericView> {
    let rows_to_matrix = |rows: Vec<Vec<f64>>, label: &str| -> dag_ml_core::Result<NumericMatrix> {
        let row_count = rows.len();
        let columns = rows.first().map(Vec::len).unwrap_or(0);
        if row_count == 0 || columns == 0 || rows.iter().any(|row| row.len() != columns) {
            return Err(not_rectangular(label));
        }
        let values = rows.into_iter().flatten().collect::<Vec<_>>();
        Ok(NumericMatrix {
            values,
            rows: row_count,
            cols: columns,
        })
    };
    let sample_ids = input
        .sample_ids
        .into_iter()
        .map(SampleId::new)
        .collect::<dag_ml_core::Result<Vec<_>>>()?;
    if input.operands.is_some() {
        return Err(CoreDagMlError::RuntimeValidation(
            "this profile does not bind additional Methods operands".into(),
        ));
    }
    let (x, y) = match input.matrices {
        Some(_) if !input.x.is_empty() || input.y.is_some() => {
            return Err(CoreDagMlError::RuntimeValidation(
                "native Methods training input gives its values both in JSON and in `matrices`"
                    .into(),
            ))
        }
        Some(shared) => std::sync::Arc::unwrap_or_clone(shared),
        None => (
            rows_to_matrix(input.x, "x")?,
            input.y.map(|rows| rows_to_matrix(rows, "y")).transpose()?,
        ),
    };
    let dataset = NumericView {
        y_validity_masks: input.y_validity_masks,
        sample_ids,
        x,
        y,
        target_names: input.target_names,
    };
    dataset.validate("native Methods input", require_targets)?;
    Ok(dataset)
}

/// Replay a raw N4MM Package V2 through the registered native Methods PLS controller.
///
/// This is deliberately distinct from the generic callback replay API.  It
/// accepts only typed numeric PREDICT views and never constructs a Python
/// operator or host-side artifact callback.
#[pyfunction]
#[pyo3(signature = (
    package_json,
    request_json,
    data_envelopes_json,
    methods_inputs_json,
    methods_library_path,
    outcome_id,
    run_id,
    warnings_json = "[]",
    diagnostics_json = "{}"
))]
#[allow(clippy::too_many_arguments)]
pub fn execute_loaded_methods_predictor_replay_json(
    py: Python<'_>,
    package_json: &str,
    request_json: &str,
    data_envelopes_json: &str,
    methods_inputs_json: &str,
    methods_library_path: &str,
    outcome_id: &str,
    run_id: &str,
    warnings_json: &str,
    diagnostics_json: &str,
) -> PyResult<String> {
    let package = PortablePredictorPackage::from_json(package_json).map_err(py_core_error)?;
    let request = TrainingReplayRequest::from_json(request_json).map_err(py_core_error)?;
    let envelopes = parse_strict_json::<BTreeMap<String, ExternalDataPlanEnvelope>>(
        data_envelopes_json,
        "native Methods replay data envelope map",
    )?;
    for envelope in envelopes.values() {
        envelope.validate().map_err(py_core_error)?;
    }
    let raw_inputs = parse_strict_json::<BTreeMap<String, MethodsTrainingInputJson>>(
        methods_inputs_json,
        "native Methods replay input map",
    )?;
    let inputs = raw_inputs
        .into_iter()
        .map(|(key, input)| Ok((key, methods_dataset_from_json(input, false)?)))
        .collect::<dag_ml_core::Result<BTreeMap<_, _>>>()
        .map_err(py_core_error)?;
    let runtime =
        runtime_from_source(std::path::Path::new(methods_library_path)).map_err(py_core_error)?;
    let warnings =
        parse_strict_json::<Vec<String>>(warnings_json, "native Methods replay warnings")?;
    let diagnostics = parse_strict_json::<BTreeMap<String, serde_json::Value>>(
        diagnostics_json,
        "native Methods replay diagnostics",
    )?;
    let outcome_id = outcome_id.to_string();
    let run_id = RunId::new(run_id).map_err(py_core_error)?;
    let outcome = py
        .detach(move || {
            nirs4all::methods::execute_loaded_methods_predictor_replay(
                MethodsPortablePredictorReplayInput {
                    package: &package,
                    request: &request,
                    data_envelopes: &envelopes,
                    methods_inputs: &inputs,
                    runtime,
                    outcome_id,
                    run_id,
                    warnings,
                    diagnostics,
                },
            )
        })
        .map_err(py_core_error)?;
    serialize_json(&outcome)
}

/// Replay a detached Package V3 full-refit child through the native Methods
/// controller registered for this invocation.
///
/// V3 deliberately has a separate wire family from Package V2: it represents
/// a fresh target-cohort refit, not the original CV/SELECT outcome.  The
/// binding therefore parses the strict child package itself and delegates only
/// to the V3 replay entry point.  Its raw N4MM artifact is
/// hydrated and released within this call; Python never supplies a handle or
/// callback.
#[pyfunction]
#[pyo3(signature = (
    package_json,
    request_json,
    data_envelopes_json,
    methods_inputs_json,
    methods_library_path,
    outcome_id,
    run_id,
    warnings_json = "[]",
    diagnostics_json = "{}"
))]
#[allow(clippy::too_many_arguments)]
pub fn execute_loaded_methods_portable_refit_replay_v3_json(
    py: Python<'_>,
    package_json: &str,
    request_json: &str,
    data_envelopes_json: &str,
    methods_inputs_json: &str,
    methods_library_path: &str,
    outcome_id: &str,
    run_id: &str,
    warnings_json: &str,
    diagnostics_json: &str,
) -> PyResult<String> {
    let package = PortableRefitPackageV3::from_json(package_json).map_err(py_core_error)?;
    let request = TrainingReplayRequest::from_json(request_json).map_err(py_core_error)?;
    let envelopes = parse_strict_json::<BTreeMap<String, ExternalDataPlanEnvelope>>(
        data_envelopes_json,
        "native Methods V3 refit replay data envelope map",
    )?;
    for envelope in envelopes.values() {
        envelope.validate().map_err(py_core_error)?;
    }
    let raw_inputs = parse_strict_json::<BTreeMap<String, MethodsTrainingInputJson>>(
        methods_inputs_json,
        "native Methods V3 refit replay input map",
    )?;
    let inputs = raw_inputs
        .into_iter()
        .map(|(key, input)| Ok((key, methods_dataset_from_json(input, false)?)))
        .collect::<dag_ml_core::Result<BTreeMap<_, _>>>()
        .map_err(py_core_error)?;
    let runtime =
        runtime_from_source(std::path::Path::new(methods_library_path)).map_err(py_core_error)?;
    let warnings =
        parse_strict_json::<Vec<String>>(warnings_json, "native Methods V3 refit replay warnings")?;
    let diagnostics = parse_strict_json::<BTreeMap<String, serde_json::Value>>(
        diagnostics_json,
        "native Methods V3 refit replay diagnostics",
    )?;
    let outcome_id = outcome_id.to_string();
    let run_id = RunId::new(run_id).map_err(py_core_error)?;
    let outcome = py
        .detach(move || {
            execute_loaded_methods_portable_refit_replay_v3(MethodsPortableRefitReplayInputV3 {
                package: &package,
                request: &request,
                data_envelopes: &envelopes,
                methods_inputs: &inputs,
                runtime,
                supplemental_controllers: RuntimeControllerRegistry::new(),
                outcome_id,
                run_id,
                warnings,
                diagnostics,
            })
        })
        .map_err(py_core_error)?;
    serialize_json(&outcome)
}
pub(crate) fn parse_strict_json<T>(json: &str, label: &str) -> PyResult<T>
where
    T: DeserializeOwned + Serialize,
{
    dag_ml_core::deserialize_external_contract(
        json,
        label,
        dag_ml_core::DagMlError::CampaignValidation,
    )
    .map_err(py_core_error)
}

/// [`parse_strict_json`] of a record that stays JSON. The record of a run is large, and has no
/// second form to compare with.
fn parse_strict_value(json: &str, label: &str) -> PyResult<serde_json::Value> {
    dag_ml_core::canonical::parse_typed_json(json).map_err(|error| {
        let refusal = format!("{label} is not a strict TCV1 JSON document: {error}");
        py_core_error(dag_ml_core::DagMlError::CampaignValidation(refusal))
    })?;
    serde_json::from_str(json).map_err(py_serde_error)
}

fn serialize_json<T: Serialize>(value: &T) -> PyResult<String> {
    serde_json::to_string(value).map_err(py_serde_error)
}

fn parse_fitted_artifact_mode(value: &str) -> PyResult<FittedArtifactMode> {
    match value {
        "allow_host_sidecar" => Ok(FittedArtifactMode::AllowHostSidecar),
        "portable_required" => Ok(FittedArtifactMode::PortableRequired),
        other => Err(py_core_error(dag_ml_core::DagMlError::RuntimeValidation(
            format!("unsupported fitted_artifact_mode `{other}`"),
        ))),
    }
}

fn parse_artifact_load_mode(value: &str) -> PyResult<ArtifactLoadMode> {
    match value {
        "host_sidecar" => Ok(ArtifactLoadMode::HostSidecar),
        "native_portable" => Ok(ArtifactLoadMode::NativePortable),
        other => Err(py_core_error(dag_ml_core::DagMlError::RuntimeValidation(
            format!("unsupported artifact_load_mode `{other}`"),
        ))),
    }
}

fn provider_controller_id() -> dag_ml_core::Result<dag_ml_core::ControllerId> {
    dag_ml_core::ControllerId::new(PY_DATA_PROVIDER_CONTROLLER_ID)
}

#[pyfunction]
pub fn methods_pls_role_pipeline_contract_json(params_json: &str) -> PyResult<String> {
    dag_ml_core::canonical::parse_typed_json(params_json)
        .map_err(|e| py_core_error(dag_ml_core::DagMlError::RuntimeValidation(e.to_string())))?;
    let params: BTreeMap<String, Value> =
        serde_json::from_str(params_json).map_err(|e| py_core_error(e.into()))?;
    let contract =
        nirs4all::methods::methods_pls_role_pipeline_contract(&params).map_err(py_core_error)?;
    serde_json::to_string(&contract).map_err(|e| py_core_error(e.into()))
}

#[pyfunction]
pub fn inspect_methods_role_pipeline_params_json(
    payload_bytes: Vec<u8>,
    methods_library_path: &str,
) -> PyResult<String> {
    let runtime =
        runtime_from_source(std::path::Path::new(methods_library_path)).map_err(py_core_error)?;
    let inspected =
        nirs4all::methods::inspect_methods_role_pipeline_params(&payload_bytes, &runtime)
            .map_err(py_core_error)?;
    serde_json::to_string(&inspected).map_err(|e| py_core_error(e.into()))
}

#[pyfunction]
fn validate_methods_plan_json(json: &str) -> PyResult<()> {
    validate_json::<dag_ml_core::ExecutionPlan>(json, |plan| {
        plan.validate()?;
        nirs4all::methods::validate_methods_classification_plan(plan)
    })
}

/// Map the host's explicit selection metric to the core metric kind.
/// `balanced_accuracy` matches nirs4all's default classification ranking metric.
fn parse_selection_metric(metric: &str) -> Result<RegressionMetricKind, CoreDagMlError> {
    match metric {
        "rmse" => Ok(RegressionMetricKind::Rmse),
        "accuracy" => Ok(RegressionMetricKind::Accuracy),
        "balanced_accuracy" => Ok(RegressionMetricKind::BalancedAccuracy),
        _ => Err(CoreDagMlError::CampaignValidation(format!(
            "unsupported in-process selection metric `{metric}`; expected rmse, accuracy or balanced_accuracy"
        ))),
    }
}

fn phase_resource_limits(
    resource_limits_json: Option<&str>,
) -> PyResult<Option<TrainingResourceLimits>> {
    let resources = resource_limits_json
        .map(strict_json_input::<TrainingResourceLimits>)
        .transpose()
        .map_err(py_serde_error)?;
    if let Some(resources) = &resources {
        resources
            .validate(&dag_ml_core::TrainingSchedulerOptions {
                kind: dag_ml_core::TrainingSchedulerKind::Sequential,
                backend: None,
                workers: 1,
            })
            .map_err(py_core_error)?;
    }
    Ok(resources)
}

/// Validate the shared CV + REFIT execution options.
fn cv_refit_options(
    selection_metric: &str,
    resource_limits_json: Option<&str>,
    refit: bool,
    refit_top_k: usize,
) -> PyResult<(RegressionMetricKind, Option<TrainingResourceLimits>)> {
    if refit_top_k == 0 || (!refit && refit_top_k != 1) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "refit_top_k must be positive and requires refit enabled",
        ));
    }
    let metric = parse_selection_metric(selection_metric).map_err(py_core_error)?;
    // Keep the legacy Python exception for the previously exposed CPU guard.
    if resource_limits_json
        .map(strict_json_input::<TrainingResourceLimits>)
        .transpose()
        .map_err(py_serde_error)?
        .is_some_and(|resources| resources.cpu_threads == 0)
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "resource limits require cpu_threads >= 1",
        ));
    }
    let resource_limits = phase_resource_limits(resource_limits_json)?;
    Ok((metric, resource_limits))
}

/// Run a CV and refit campaign on the inputs of `methods_inputs_json`.
///
/// `matrices` optionally gives the X and y that every input shares, each as
/// `(bytes, rows, columns)` with row-major little-endian doubles. The JSON
/// inputs then keep their identities and names, with an empty `x` and no `y`.
#[pyfunction]
#[pyo3(signature = (
    dsl_json,
    envelope_json,
    methods_inputs_json,
    methods_library_path,
    selection_metric,
    resource_limits_json = None,
    refit = true,
    refit_top_k = 1,
    host_manifests_json=None, op_callback=None, training_sample_ids=None, matrices=None,
))]
#[allow(clippy::too_many_arguments)]
pub fn run_cv_refit_methods_in_process<'py>(
    py: Python<'py>,
    dsl_json: &str,
    envelope_json: &str,
    methods_inputs_json: &str,
    methods_library_path: &str,
    selection_metric: &str,
    resource_limits_json: Option<&str>,
    refit: bool,
    refit_top_k: usize,
    host_manifests_json: Option<&str>,
    op_callback: Option<Py<PyAny>>,
    training_sample_ids: Option<Vec<String>>,
    matrices: Option<(MatrixBytes<'py>, Option<MatrixBytes<'py>>)>,
) -> PyResult<(String, Bound<'py, pyo3::types::PyDict>)> {
    use pyo3::types::{PyBytes, PyDict};

    let (metric, resource_limits) =
        cv_refit_options(selection_metric, resource_limits_json, refit, refit_top_k)?;
    let runtime =
        runtime_from_source(std::path::Path::new(methods_library_path)).map_err(py_core_error)?;
    let mut controller_registry =
        nirs4all::methods::methods_estimator_controller_registry(&runtime)
            .map_err(py_core_error)?;
    let mut hosts = BTreeSet::new();
    if let Some(json) = host_manifests_json {
        for manifest in
            parse_strict_json::<Vec<dag_ml_core::ControllerManifest>>(json, "host controllers")?
        {
            hosts.insert(manifest.controller_id.clone());
            controller_registry
                .register(manifest)
                .map_err(py_core_error)?;
        }
    }
    if hosts.is_empty() == op_callback.is_some() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "host manifests and operator callback must be supplied together",
        ));
    }
    let envelope: ExternalDataPlanEnvelope =
        strict_json_input(envelope_json).map_err(py_serde_error)?;
    use dag_ml_core::{
        build_explicit_phase_plan, parse_pipeline_dsl_json, ExplicitPhaseDataProvider, Phase,
        RunContext, SequentialScheduler,
    };
    let mut raw = parse_strict_json::<BTreeMap<String, MethodsTrainingInputJson>>(
        methods_inputs_json,
        "native Methods input map",
    )?;
    let owner = ControllerId::new("controller:data.provider").map_err(py_core_error)?;
    enum Campaign {
        Full(Box<dag_ml_core::ExecutionPlan>, Vec<SampleId>),
        Cv(Box<dag_ml_core::cv_refit::CvRefitCampaign>),
    }
    let campaign = if let Some(ids) = training_sample_ids {
        if !refit || refit_top_k != 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "explicit training ids require a single full refit",
            ));
        }
        let training = ids
            .into_iter()
            .map(SampleId::new)
            .collect::<dag_ml_core::Result<Vec<_>>>()
            .map_err(py_core_error)?;
        let dsl = parse_pipeline_dsl_json(dsl_json.as_bytes()).map_err(py_core_error)?;
        let plan = build_explicit_phase_plan(
            &dsl,
            &envelope,
            &controller_registry,
            Phase::Refit,
            Some(&training),
        )
        .map_err(py_core_error)?;
        Campaign::Full(Box::new(plan), training)
    } else {
        Campaign::Cv(Box::new(
            compile_cv_refit_campaign(dsl_json, envelope.clone(), &controller_registry)
                .map_err(py_core_error)?,
        ))
    };
    let plan = match &campaign {
        Campaign::Full(plan, _) => plan.as_ref(),
        Campaign::Cv(cv) => &cv.plan,
    };
    let relations = envelope.coordinator_relations.as_ref();
    nirs4all::methods::validate_methods_classification_plan(plan).map_err(py_core_error)?;
    // Before host registration the compiler registry contains only Core
    // controllers, including the stateless, evaluation-only feature join.
    let bindings = plan
        .node_plans
        .values()
        .flat_map(|node| node.data_bindings.iter().cloned())
        .collect::<Vec<_>>();
    if let Some((x, y)) = matrices {
        let decode = |matrix: MatrixBytes<'_>, label: &str| {
            let size = matrix.0.as_bytes().len();
            let cells = matrix.1.checked_mul(matrix.2);
            if size == 0 || cells.and_then(|cells| cells.checked_mul(8)) != Some(size) {
                return Err(py_core_error(not_rectangular(label)));
            }
            Ok(matrix_from_bytes(matrix))
        };
        let x = decode(x, "x")?;
        let y = y.map(|y| decode(y, "y")).transpose()?;
        let shared = SharedMatrices::new((x, y));
        for input in raw.values_mut() {
            input.matrices = Some(shared.clone());
        }
    }
    let (inputs, operands) =
        prepare_inputs(raw, false, &bindings, |_| relations).map_err(py_core_error)?;
    let mut runtime_controllers = RuntimeControllerRegistry::new();
    let store = nirs4all::methods::register_host_feature_store(
        &mut runtime_controllers,
        runtime,
        operands,
        None,
        relations,
        Some(&plan.graph_plan.graph),
    )
    .map_err(py_core_error)?;
    if let Some(callback) = op_callback {
        for id in &hosts {
            runtime_controllers
                .register(Box::new(HostOperator {
                    id: id.clone(),
                    store: store.clone(),
                    callback: callback.clone_ref(py),
                }))
                .map_err(py_core_error)?;
        }
    }

    let (payload, payloads) = py
        .detach(move || {
            let mut payloads = BTreeMap::new();
            let mut capture = |id: &ControllerId,
                               artifact: &dag_ml_core::ArtifactRef|
             -> dag_ml_core::Result<()> {
                if !hosts.contains(id) {
                    let controller = runtime_controllers.get(id).ok_or_else(|| {
                        CoreDagMlError::RuntimeValidation(format!("missing REFIT controller {id}"))
                    })?;
                    let payload = controller
                        .export_artifact_payload(&artifact.id)?
                        .ok_or_else(|| {
                            CoreDagMlError::RuntimeValidation(format!(
                                "native controller {id} exported no payload for REFIT artifact {}",
                                artifact.id
                            ))
                        })?;
                    payloads.insert(artifact.id.to_string(), payload);
                }
                Ok(())
            };
            let payload = match campaign {
                Campaign::Full(plan, training) => {
                    let raw = ExplicitPhaseDataProvider::new(owner, envelope, Some(training))?;
                    let provider = MethodsInputProvider::new(raw, &bindings, inputs)?;
                    let mut context = RunContext::new(
                        RunId::new(format!("run:{}:refit", plan.id))?,
                        plan.campaign.root_seed,
                    );
                    context.resource_limits = resource_limits;
                    let results = SequentialScheduler.execute_campaign_phase_with_data_provider(
                        &plan,
                        &runtime_controllers,
                        &provider,
                        &mut context,
                        Phase::Refit,
                    )?;
                    for result in &results {
                        for artifact in &result.artifacts {
                            capture(&plan.node_plans[&result.node_id].controller_id, artifact)?;
                        }
                    }
                    let scores = context.build_score_set(plan.id.clone(), None);
                    serde_json::json!({"node_results":results,"scores":scores,"phase":Phase::Refit,"node_timings":context.node_timings()})
                }
                Campaign::Cv(campaign) => {
                    let raw = InMemoryDataProvider::with_envelope(owner, envelope)?;
                    let provider = MethodsInputProvider::new(raw, &bindings, inputs)?;
                    let run = execute_cv_refit(
                        &campaign,
                        &runtime_controllers,
                        &provider,
                        metric,
                        resource_limits,
                        refit,
                        refit_top_k,
                        campaign.plan.campaign.root_seed.unwrap_or(0),
                    )?;
                    for record in &run.refit_artifacts {
                        capture(&record.controller_id, &record.artifact)?;
                    }
                    let mut payload = run.payload;
                    payload["refit_artifacts"] = serde_json::to_value(&run.refit_artifacts)?;
                    payload
                }
            };
            Ok::<_, CoreDagMlError>((payload, payloads))
        })
        .map_err(py_core_error)?;
    let refit_payloads = PyDict::new(py);
    for (artifact_id, bytes) in payloads {
        refit_payloads.set_item(artifact_id, PyBytes::new(py, &bytes))?;
    }
    Ok((
        serde_json::to_string(&payload).map_err(py_serde_error)?,
        refit_payloads,
    ))
}

/// Identities, row-major values and width of one partition. The values are a
/// writable `memoryview` of doubles, which NumPy reads without a Python object per value.
fn host_rows<'py>(
    py: Python<'py>,
    rows: &NumericView,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, usize)> {
    let bytes = crate::host::number_buffer(py, &rows.x.values)?;
    let view = py.import("builtins")?.getattr("memoryview")?;
    let view = view.call1((bytes,))?.call_method1("cast", ("d",))?;
    Ok((
        pythonize::pythonize(py, &rows.sample_ids)?,
        view,
        rows.x.cols,
    ))
}

struct HostOperator {
    id: ControllerId,
    store: nirs4all::methods::FeatureStore,
    callback: Py<PyAny>,
}

impl dag_ml_core::RuntimeController for HostOperator {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }
    fn invoke(&self, _: &dag_ml_core::NodeTask) -> Result<dag_ml_core::NodeResult, CoreDagMlError> {
        Err(CoreDagMlError::RuntimeValidation(
            "mixed host operator requires scheduler data".into(),
        ))
    }
    fn invoke_with_data_provider(
        &self,
        task: &dag_ml_core::NodeTask,
        provider: &dyn RuntimeDataProvider,
    ) -> Result<dag_ml_core::NodeResult, CoreDagMlError> {
        self.store
            .invoke_host(task, provider, |fit, validation, test, columns| {
                Python::attach(|py| {
                    let result = self.callback.bind(py).call1((
                        pythonize::pythonize(py, task)?,
                        host_rows(py, fit)?,
                        validation.map(|rows| host_rows(py, rows)).transpose()?,
                        test.map(|rows| host_rows(py, rows)).transpose()?,
                        columns,
                    ))?;
                    type Views<'py> = (
                        MatrixBytes<'py>,
                        Option<MatrixBytes<'py>>,
                        Option<MatrixBytes<'py>>,
                        bool,
                    );
                    type Response<'py> = (Bound<'py, PyAny>, Option<Views<'py>>);
                    let (node, output): Response<'_> = result.extract()?;
                    Ok::<_, PyErr>((
                        pythonize::depythonize(&node)?,
                        output.map(|(fit, validation, test, column_aligned)| {
                            nirs4all::methods::HostTransform {
                                fit: matrix_from_bytes(fit),
                                validation: validation.map(matrix_from_bytes),
                                test: test.map(matrix_from_bytes),
                                column_aligned,
                            }
                        }),
                    ))
                })
                .map_err(|error| {
                    // Its text is the error of the operator, for the user.
                    let failure = Python::attach(|py| {
                        let class = py.import("dag_ml").ok()?.getattr("OperatorFailure").ok()?;
                        let failed = error.value(py).is_instance(&class).ok()?;
                        failed.then(|| error.value(py).to_string())
                    });
                    let text = failure.clone().unwrap_or_else(|| error.to_string());
                    CoreDagMlError::RuntimeValidation(format!(
                        "host operator {}: {text}",
                        task.node_plan.node_id
                    ))
                    .caused_by_operator(failure)
                })
            })
    }
}
/// Write each matrix of the caller where the request names it.
fn fill_matrices(
    py: Python<'_>,
    request: &mut serde_json::Value,
    matrices: &[pyo3::buffer::PyBuffer<f64>],
) -> PyResult<()> {
    let invalid = pyo3::exceptions::PyValueError::new_err::<&str>;
    let datasets = request
        .get_mut("datasets")
        .and_then(serde_json::Value::as_array_mut)
        .into_iter()
        .flatten();
    let records = datasets.filter_map(serde_json::Value::as_object_mut);
    let records = records.flat_map(|item| item.iter_mut());
    let records = records.filter(|(name, _)| {
        ["dataset", "score_data", "calibration_data", "test_data"].contains(&name.as_str())
    });
    let sources =
        records.filter_map(|(_, record)| record.pointer_mut("/dataset/sources")?.as_array_mut());
    for source in sources.flatten() {
        let array = &source["array"];
        let Some(number) = array["values"]["matrix"].as_u64() else {
            continue;
        };
        let matrix = matrices.get(number as usize);
        let matrix = matrix.ok_or_else(|| invalid("the request names an absent matrix"))?;
        let [rows, columns] = matrix.shape() else {
            return Err(invalid("a matrix has rows and columns"));
        };
        if array["shape"] != serde_json::json!([rows, columns]) || array["dtype"] != "float64" {
            return Err(invalid(
                "a matrix differs from the shape or the type of its source",
            ));
        }
        let (rows, columns) = (*rows, *columns);
        let cells = matrix.to_vec(py)?;
        let infinite = cells.iter().filter(|cell| cell.is_infinite()).count();
        if infinite > 0 {
            let name = &source["name"];
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "the source {name} has {infinite} infinite value(s): replace them, or write NaN where a value is missing"
            )));
        }
        // NaN is a missing value, which is null in a record.
        let row = |at: usize| serde_json::json!(cells[at * columns..(at + 1) * columns]);
        source["array"]["values"] = (0..rows).map(row).collect();
    }
    Ok(())
}

/// Execute the public IO-backed workflow without a CLI. `hosts` run the operators that
/// Methods does not have, one for each language. `progress` receives each finished task, and
/// `trials` the finished trials of `tuning` after each new one.
/// `matrices` are the sources whose `values` are `{"matrix": number}`, as rows of float64.
/// `states` are the fitted states of the records in the request, whose text has `null` for
/// each one. The answer is the JSON of the result, with the states that its records name.
#[pyfunction]
#[pyo3(signature = (request, source_id, library, run_id, hosts=Vec::new(), progress=None, matrices=Vec::new(), trials=None, states=Vec::new()))]
#[allow(clippy::too_many_arguments)]
fn run_pipeline_json<'py>(
    py: Python<'py>,
    request: &str,
    source_id: &str,
    library: &str,
    run_id: &str,
    hosts: Vec<Bound<'_, PyAny>>,
    progress: Option<Py<PyAny>>,
    matrices: Vec<pyo3::buffer::PyBuffer<f64>>,
    trials: Option<Py<PyAny>>,
    states: Vec<PyBackedBytes>,
) -> PyResult<crate::host::Answer<'py>> {
    let mut record = parse_strict_value(request, "pipeline request")?;
    fill_matrices(py, &mut record, &matrices)?;
    let answer = crate::host::beside(py, states, || {
        let output = crate::host::run_watched(py, hosts, progress, trials, || {
            nirs4all::pipeline_workflow::run_pipeline(&record, source_id, library.as_ref(), run_id)
        })?;
        serialize_json(&output)
    });
    release_freed_memory();
    answer
}

/// Give the memory of a finished run back to the system. Its record was millions of small
/// values, whose pages glibc keeps although Python, with its own allocator, cannot use them.
fn release_freed_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> std::ffi::c_int;
        }
        // SAFETY: a function of glibc without a condition on its caller.
        unsafe { malloc_trim(0) };
    }
}

/// The results of one or several runs. It answers the requests of `results-read`.
#[pyclass(frozen)]
struct ResultsReader(nirs4all::results::ResultsReader);

#[pymethods]
impl ResultsReader {
    #[new]
    fn new(results: &str) -> PyResult<Self> {
        nirs4all::results::ResultsReader::from_json(results)
            .map(Self)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    fn read(&self, request: &str) -> PyResult<String> {
        let request = parse_strict_json(request, "results request")?;
        let rows = self.0.read(&request);
        serialize_json(&rows.map_err(pyo3::exceptions::PyValueError::new_err)?)
    }
}

/// Predict new rows with a stored pipeline. Its `x` is a list of rows, or `{"matrix": number}`
/// for one of `matrices`, as rows of float64. `states` are as for `run_pipeline_json`.
#[pyfunction]
#[pyo3(signature = (request, library, run_id, hosts=Vec::new(), matrices=Vec::new(), states=Vec::new()))]
fn predict_pipeline_json(
    py: Python<'_>,
    request: &str,
    library: &str,
    run_id: &str,
    hosts: Vec<Bound<'_, PyAny>>,
    matrices: Vec<pyo3::buffer::PyBuffer<f64>>,
    states: Vec<PyBackedBytes>,
) -> PyResult<String> {
    use nirs4all::pipeline_workflow::{predict_pipeline, predict_pipeline_matrix};
    on_rows(py, request, hosts, matrices, states, |record, x| {
        Ok(match x {
            Some(x) => predict_pipeline_matrix(record, x, library.as_ref(), run_id)?,
            None => predict_pipeline(record, library.as_ref(), run_id)?,
        })
    })
}

/// New rows after the fitted steps of a stored pipeline. The arguments are those of
/// `predict_pipeline_json`, and the request has an optional `step`.
#[pyfunction]
#[pyo3(signature = (request, library, run_id, hosts=Vec::new(), matrices=Vec::new(), states=Vec::new()))]
fn transform_pipeline_json(
    py: Python<'_>,
    request: &str,
    library: &str,
    run_id: &str,
    hosts: Vec<Bound<'_, PyAny>>,
    matrices: Vec<pyo3::buffer::PyBuffer<f64>>,
    states: Vec<PyBackedBytes>,
) -> PyResult<String> {
    use nirs4all::pipeline_workflow::{transform_pipeline, transform_pipeline_matrix};
    on_rows(py, request, hosts, matrices, states, |record, x| {
        Ok(match x {
            Some(x) => transform_pipeline_matrix(record, x, library.as_ref(), run_id)?,
            None => transform_pipeline(record, library.as_ref(), run_id)?,
        })
    })
}

/// The answer of `ask` for a request whose `x` can be one of `matrices`.
fn on_rows(
    py: Python<'_>,
    request: &str,
    hosts: Vec<Bound<'_, PyAny>>,
    matrices: Vec<pyo3::buffer::PyBuffer<f64>>,
    states: Vec<PyBackedBytes>,
    ask: impl FnOnce(
            &serde_json::Value,
            Option<dag_ml_core::NumericMatrix>,
        ) -> Result<serde_json::Value, nirs4all::runs::RunError>
        + Send,
) -> PyResult<String> {
    let invalid = pyo3::exceptions::PyValueError::new_err::<&str>;
    let record = parse_strict_value(request, "rows for a pipeline")?;
    let mut given = None;
    if let Some(number) = record["x"]["matrix"].as_u64() {
        let matrix = matrices.get(number as usize);
        let matrix = matrix.ok_or_else(|| invalid("the request names an absent matrix"))?;
        let [rows, cols] = *matrix.shape() else {
            return Err(invalid("a matrix has rows and columns"));
        };
        let values = matrix.to_vec(py)?;
        given = Some(dag_ml_core::NumericMatrix { values, rows, cols });
    }
    let (answer, _) = crate::host::beside(py, states, || {
        let output = crate::host::run_with(py, hosts, || ask(&record, given))?;
        serialize_json(&output)
    })?;
    Ok(answer)
}

/// Explain the predictions of a stored pipeline, whose operators can belong to `hosts`.
/// `states` are as for `run_pipeline_json`.
#[pyfunction]
#[pyo3(signature = (request, library, run_id, hosts=Vec::new(), states=Vec::new()))]
fn explain_pipeline_json(
    py: Python<'_>,
    request: &str,
    library: &str,
    run_id: &str,
    hosts: Vec<Bound<'_, PyAny>>,
    states: Vec<PyBackedBytes>,
) -> PyResult<String> {
    let record = parse_strict_value(request, "pipeline explanation")?;
    let (answer, _) = crate::host::beside(py, states, || {
        let output = crate::host::run_with(py, hosts, || {
            use nirs4all::pipeline_workflow::explain_pipeline;
            Ok(explain_pipeline(&record, library.as_ref(), run_id)?)
        })?;
        serialize_json(&output)
    })?;
    Ok(answer)
}

/// Gather the requested population in Core before invoking the structured operation.
#[pyfunction]
fn run_numerical_procedure_json(py: Python<'_>, request: &str, library: &str) -> PyResult<String> {
    let request = parse_strict_json(request, "numerical procedure")?;
    runtime_from_source(library.as_ref()).map_err(py_core_error)?;
    let result = py
        .detach(|| nirs4all::procedure_charts::run_numerical_procedure(&request))
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
    serialize_json(&result)
}

#[pyfunction]
fn run_procedure_json(
    py: Python<'_>,
    source: &str,
    operation: &str,
    library: &str,
    package_id: &str,
) -> PyResult<String> {
    let source = parse_strict_json(source, "procedure source")?;
    let operation = parse_strict_json(operation, "procedure operation")?;
    runtime_from_source(library.as_ref()).map_err(py_core_error)?;
    let result = py
        .detach(|| nirs4all::procedure_charts::run_procedure(&source, &operation, package_id))
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
    serialize_json(&result.record)
}

/// Project native augmentation lineage to the identities minted by DAG.
#[pyfunction]
fn generated_sample_ids_json(node_id: &str, parents: &str, mixing: &str) -> PyResult<String> {
    let parents: Vec<SampleId> = parse_strict_json(parents, "parents")?;
    let mixing: Option<Vec<dag_ml_core::runtime::AugmentationMix>> =
        parse_strict_json(mixing, "mixing")?;
    if mixing
        .as_ref()
        .is_some_and(|rows| rows.len() != parents.len())
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "mixing count differs from parent count",
        ));
    }
    let node = dag_ml_core::NodeId::new(node_id).map_err(py_core_error)?;
    serialize_json(
        &dag_ml_core::runtime::generated_sample_ids(&node, &parents, mixing.as_deref())
            .map_err(py_core_error)?,
    )
}

#[pyfunction]
fn configure_methods_runtime(library_path: &str) -> PyResult<String> {
    runtime_from_source(std::path::Path::new(library_path)).map_err(py_core_error)?;
    Ok(std::fs::canonicalize(library_path)?.display().to_string())
}

#[pyfunction]
fn n4m_host_controller_specs_json(manifest_json: &str) -> PyResult<String> {
    let specs =
        nirs4all::methods::n4m_host_controller_specs(manifest_json).map_err(py_core_error)?;
    serde_json::to_string(&specs).map_err(py_serde_error)
}

/// `n4m:<method_id>` references of the X-only generic procedures of an n4m
/// method manifest, for a controller manifest's `terminal_procedures`.
#[pyfunction]
fn n4m_terminal_procedure_refs_json(manifest_json: &str) -> PyResult<String> {
    let refs =
        nirs4all::methods::n4m_terminal_procedure_refs(manifest_json).map_err(py_core_error)?;
    serde_json::to_string(&refs).map_err(py_serde_error)
}

/// `n4m:<method_id>` -> role -> usage of the generic procedures that bind a
/// Methods reference role, for a controller manifest's
/// `terminal_procedure_roles`.
#[pyfunction]
fn n4m_terminal_procedure_role_refs_json(manifest_json: &str) -> PyResult<String> {
    let refs = nirs4all::methods::n4m_terminal_procedure_role_refs(manifest_json)
        .map_err(py_core_error)?;
    serde_json::to_string(&refs).map_err(py_serde_error)
}

#[pyfunction]
fn validate_native_fold_hpo_state_json(json: &str) -> PyResult<()> {
    validate_json::<dag_ml_core::NativeFoldHpoState>(json, |state| {
        state.validate()?;
        nirs4all::methods::validate_methods_fold_studies(state)
    })
}

/// Read scope evidence after complete containing-package validation.
#[pyfunction]
fn native_fold_hpo_state_from_package_json(package_json: &str) -> PyResult<String> {
    let state = nirs4all::methods::read_methods_predictor_package(package_json)
        .map_err(py_core_error)?
        .execution_bundle
        .native_fold_hpo_state
        .ok_or_else(|| {
            py_core_error(CoreDagMlError::RuntimeValidation(
                "package has no typed native fold HPO state".into(),
            ))
        })?;
    serde_json::to_string(&state).map_err(py_serde_error)
}

fn validate_json<T>(
    json: &str,
    validate: impl FnOnce(&T) -> dag_ml_core::Result<()>,
) -> PyResult<()>
where
    T: DeserializeOwned + serde::Serialize,
{
    parse_and_validate::<T>(json, validate).map(|_| ())
}

pub(crate) fn strict_json_input<T: DeserializeOwned + serde::Serialize>(
    json: &str,
) -> serde_json::Result<T> {
    dag_ml_core::deserialize_external_contract(
        json,
        "Python binding contract",
        dag_ml_core::DagMlError::RuntimeValidation,
    )
    .map_err(<serde_json::Error as serde::de::Error>::custom)
}

fn parse_and_validate<T>(
    json: &str,
    validate: impl FnOnce(&T) -> dag_ml_core::Result<()>,
) -> PyResult<T>
where
    T: DeserializeOwned + serde::Serialize,
{
    let value = strict_json_input::<T>(json).map_err(py_serde_error)?;
    validate(&value).map_err(py_core_error)?;
    Ok(value)
}

fn py_serde_error(error: serde_json::Error) -> PyErr {
    py_core_error(CoreDagMlError::Serialization(error))
}

fn py_core_error(error: CoreDagMlError) -> PyErr {
    Python::attach(|py| {
        let descriptor = error.descriptor();
        let instance: PyResult<Bound<'_, PyAny>> = (|| {
            let exc_type =
                py.import("dag_ml._dag_ml")?
                    .getattr(match descriptor.category.as_str() {
                        "validation" => "DagMlValidationError",
                        "runtime" => "DagMlRuntimeError",
                        "data" => "DagMlDataError",
                        "controller" => "DagMlControllerError",
                        "bundle" => "DagMlBundleError",
                        "lineage" => "DagMlLineageError",
                        "replay" => "DagMlReplayError",
                        "security" => "DagMlSecurityError",
                        "compatibility" => "DagMlCompatibilityError",
                        "internal" => "DagMlInternalError",
                        _ => "DagMlError",
                    })?;
            let instance = exc_type.call1((descriptor.message.clone(),))?;
            instance.setattr("category", descriptor.category.as_str())?;
            instance.setattr("code", descriptor.code.as_str())?;
            instance.setattr("severity", descriptor.severity.as_str())?;
            instance.setattr("remediation_hint", descriptor.remediation_hint.as_str())?;

            let context_json =
                serde_json::to_string(&descriptor.context).unwrap_or_else(|_| "{}".to_string());
            let descriptor_json =
                serde_json::to_string(&descriptor).unwrap_or_else(|_| descriptor.message.clone());
            let context = py.import("json")?.call_method1("loads", (&context_json,))?;
            instance.setattr("context", context)?;
            instance.setattr("context_json", context_json)?;
            instance.setattr("descriptor_json", descriptor_json)?;
            Ok(instance)
        })();

        match instance {
            Ok(instance) => PyErr::from_value(instance),
            Err(_) => pyo3::exceptions::PyRuntimeError::new_err(error.to_string()),
        }
    })
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(run_numerical_procedure_json, module)?)?;
    module.add_function(wrap_pyfunction!(run_pipeline_json, module)?)?;
    module.add_class::<ResultsReader>()?;
    let unsupported = module.py().get_type::<crate::host::UnsupportedRecipe>();
    module.add("UnsupportedRecipe", unsupported)?;
    module.add_function(wrap_pyfunction!(predict_pipeline_json, module)?)?;
    module.add_function(wrap_pyfunction!(explain_pipeline_json, module)?)?;
    module.add_function(wrap_pyfunction!(transform_pipeline_json, module)?)?;
    module.add_function(wrap_pyfunction!(run_procedure_json, module)?)?;
    module.add_function(wrap_pyfunction!(generated_sample_ids_json, module)?)?;
    module.add_class::<TrainingResult>()?;
    module.add_class::<MethodsTerminalPredictionReceipt>()?;
    module.add_class::<MethodsTerminalPredictionResult>()?;
    module.add_function(wrap_pyfunction!(execute_methods_training_json, module)?)?;
    module.add_function(wrap_pyfunction!(
        execute_methods_cv_refit_terminal_predict_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        execute_methods_portable_full_refit_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        execute_loaded_methods_predictor_replay_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        execute_loaded_methods_portable_refit_replay_v3_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        methods_pls_role_pipeline_contract_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        inspect_methods_role_pipeline_params_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(validate_methods_plan_json, module)?)?;
    module.add_function(wrap_pyfunction!(run_cv_refit_methods_in_process, module)?)?;
    module.add_function(wrap_pyfunction!(configure_methods_runtime, module)?)?;
    module.add_function(wrap_pyfunction!(n4m_host_controller_specs_json, module)?)?;
    module.add_function(wrap_pyfunction!(n4m_terminal_procedure_refs_json, module)?)?;
    module.add_function(wrap_pyfunction!(
        n4m_terminal_procedure_role_refs_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        validate_native_fold_hpo_state_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        native_fold_hpo_state_from_package_json,
        module
    )?)?;
    Ok(())
}

/// Keep the explicit absolute-path requirement of the native binding, while
/// sharing Core's immutable runtime image with archive and workflow calls.
fn runtime_from_source(
    path: &std::path::Path,
) -> Result<nirs4all::methods::MethodsRuntime, CoreDagMlError> {
    if !path.is_absolute() {
        return Err(CoreDagMlError::RuntimeValidation(
            "libn4m path must be absolute".into(),
        ));
    }
    nirs4all::methods::configure_methods_runtime_for_source(path)
        .map_err(|error| CoreDagMlError::RuntimeValidation(error.to_string()))
}

#[cfg(test)]
mod tests;

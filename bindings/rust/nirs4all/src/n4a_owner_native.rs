//! Native same-byte actions. IO owns decoding and materialization; DAG owns
//! admission, replay and calibration. No executable authority is deserialized.
//!
//! Runtime-free preparation and sealing live in `n4a_owner_portable`. This
//! module adds what needs the attested native Methods runtime: producing,
//! replaying, calibrating and retraining.
use std::collections::BTreeMap;
use std::path::Path;

use crate::methods::facets::*;
use dag_ml_core::artifact_facets::*;
#[cfg(test)]
use dag_ml_core::{ArtifactLoadMode, SampleId};
use dag_ml_core::{
    ExternalDataPlanEnvelope, NumericView, RunId, SampleRelationSet, TrainingOutcome,
    TrainingReplayOutcome,
};
use nirs4all_io_core::materialize::DatasetPackage;
#[cfg(test)]
use serde_json::json;

#[cfg(test)]
use crate::archive_codec::sha256;
use crate::n4a::*;
#[cfg(test)]
use crate::n4a_owner_portable::io_package_provider::validate_disjoint_calibration_relations;
use crate::n4a_owner_portable::*;
pub use crate::n4a_owner_portable::{
    parse_native_recipe_json, read_n4a_training_view, N4aTrainingView, NativeActionError,
    NativeActionReceipt, NativeBindingReceipt, NativeInput, NativeProduction, NativeSchemaPolicy,
    NATIVE_ACTION_FEATURES,
};
use crate::native_methods_replay::configure_attested_methods_runtime;
use crate::pipeline_workflow::dsl_cut_target::{CUT_POINTS, CUT_TARGETS};
use crate::pipeline_workflow::{
    fit_unscored_pipeline, train_native_pipeline_for_export, NativePipelineRecipe,
    NativePipelineStep,
};
use crate::DatasetPackageMethodsProvider;

#[path = "recipe_archive.rs"]
pub(crate) mod recipe_archive;
pub use recipe_archive::{recipe_archive, recipe_record};
#[path = "fitted_model.rs"]
mod fitted_model;
pub use fitted_model::{
    host_model, host_step, model_steps, predict_model, predict_request, predict_rows,
    retrain_model, retrain_request, transform_rows, ModelFile, ModelSource,
};
pub(crate) use fitted_model::{model_fields, retrains_run};

/// Explicit runtime identity; evaluated only after all static checks.
#[derive(Clone, Copy)]
pub struct NativeRuntime<'a> {
    pub library: &'a Path,
    pub expected_sha256: &'a str,
}

pub struct NativeActionRequest<'a> {
    pub entrypoint: &'a str,
    pub input: NativeInput<'a>,
    pub source_id: &'a str,
    pub partition: &'a str,
    pub schema_policy: NativeSchemaPolicy,
    pub request_id: &'a str,
    pub run_id: &'a str,
    pub memory_budget: N4aMemoryBudget,
    pub runtime: NativeRuntime<'a>,
}

pub struct NativeCalibrationOptions {
    pub coverages: Vec<f64>,
    pub multi_target_policy: dag_ml_core::ConformalMultiTargetPolicy,
    pub small_sample_policy: dag_ml_core::ConformalSmallSamplePolicy,
}
impl Default for NativeCalibrationOptions {
    fn default() -> Self {
        Self {
            coverages: vec![0.95],
            multi_target_policy: dag_ml_core::ConformalMultiTargetPolicy::Marginal,
            small_sample_policy: dag_ml_core::ConformalSmallSamplePolicy::Error,
        }
    }
}

pub struct NativePrediction {
    pub replay: TrainingReplayOutcome,
    pub receipt: NativeActionReceipt,
    /// Host presentation axis, outside the signed replay: the sample IDs of
    /// the selected source and `request.partition`, exactly as IO emitted them
    /// in physical record order. The replay keeps the owner's own (sorted)
    /// order and is never reordered or rewritten. IO guarantees these IDs are
    /// unique within the partition and cover exactly its rows.
    pub sample_ids: Vec<String>,
}
pub struct NativeCalibration {
    pub container: OwnedN4a,
    pub replay: TrainingReplayOutcome,
    pub receipt: NativeActionReceipt,
}

/// Private consuming adapter. No caller can supply a provider, cohort, matrix
/// or envelope; these fields are built together from the retained IO package.
struct IoSnapshot {
    keys: Vec<String>,
    dataset: NumericView,
    envelope: ExternalDataPlanEnvelope,
}
impl MethodsFacetCohortOwner for IoSnapshot {
    fn into_bindings(self) -> FacetResult<BTreeMap<String, MethodsFacetBinding>> {
        let binding = |key| {
            let binding = MethodsFacetBinding {
                dataset: self.dataset.clone(),
                envelope: self.envelope.clone(),
            };
            (key, binding)
        };
        Ok(self.keys.into_iter().map(binding).collect())
    }
}

fn prepare(
    container: &OwnedN4a,
    request: &NativeActionRequest<'_>,
    calibrating: bool,
) -> ActionResult<Prepared> {
    let NativeRuntime {
        library,
        expected_sha256,
    } = request.runtime;
    prepare_action(
        container,
        &ActionInput {
            entrypoint: request.entrypoint,
            input: request.input,
            source_id: request.source_id,
            partition: request.partition,
            schema_policy: request.schema_policy,
            memory_budget: request.memory_budget,
            runtime: &|| {
                configure_attested_methods_runtime(library, expected_sha256)?;
                Ok(())
            },
        },
        if calibrating {
            PrepareMode::Calibrate(validate_independent_record)
        } else {
            PrepareMode::Predict
        },
    )
}

fn replay(
    prepared: Prepared,
    request_id: &str,
    run_id: &str,
    runtime: NativeRuntime<'_>,
) -> ActionResult<(PreparedReplay, TrainingReplayOutcome)> {
    match execute(prepared, request_id, run_id, runtime)? {
        (prepared, FacetMethodsReplayOutcome::Predictor(result)) => Ok((prepared, *result)),
        _ => Err(unsupported(
            "the archive holds an unscored model: use predict_n4a_model",
        )),
    }
}

fn execute(
    prepared: Prepared,
    request_id: &str,
    run_id: &str,
    runtime: NativeRuntime<'_>,
) -> ActionResult<(PreparedReplay, FacetMethodsReplayOutcome)> {
    let Prepared {
        snapshot,
        root_id,
        outcome_id,
        binding_id,
        package,
        relations,
        cohort_keys,
        cohort,
        receipt,
        sample_ids,
        warnings,
    } = prepared;
    let cohort = freeze_methods_facet_cohort(IoSnapshot {
        keys: cohort_keys,
        envelope: receipt.envelope.clone(),
        dataset: cohort,
    })?;
    let replay_request = match snapshot.context.owner_proofs[&root_id].predictor_package() {
        Some(predictor) => {
            FacetPredictRequest::Replay(predict_replay_request(predictor, &binding_id, request_id)?)
        }
        None => FacetPredictRequest::InitialRefit {
            output_ids: vec![binding_id.clone()],
        },
    };
    let run_id = RunId::new(run_id)?;
    let admitted = admit_facet_predict(
        &snapshot.graph,
        &snapshot.context,
        &snapshot.members,
        &root_id,
        replay_request,
        cohort,
    )?;
    // All owner/static preflight, schema, record and independence work precedes
    // attestation and runtime configuration; preserve the closed owner error.
    let runtime = configure_attested_methods_runtime(runtime.library, runtime.expected_sha256)?;
    let result = execute_admitted_methods_facet_replay(
        admitted,
        runtime,
        format!("outcome:{request_id}"),
        run_id,
        warnings,
    )?;
    Ok((
        PreparedReplay {
            snapshot,
            root_id,
            outcome_id,
            binding_id,
            package,
            relations,
            receipt,
            sample_ids,
        },
        result,
    ))
}
struct PreparedReplay {
    snapshot: ArtifactFacetExport,
    root_id: String,
    outcome_id: Option<String>,
    binding_id: String,
    package: DatasetPackage,
    relations: SampleRelationSet,
    receipt: NativeActionReceipt,
    sample_ids: Vec<String>,
}

pub fn predict_n4a_native(
    container: &OwnedN4a,
    request: NativeActionRequest<'_>,
) -> ActionResult<NativePrediction> {
    let prepared = prepare_prediction(container, &request)?;
    predict_prepared(
        prepared,
        request.request_id,
        request.run_id,
        request.runtime,
    )
}

/// Every check of a prediction that needs no Methods runtime.
pub(crate) fn prepare_prediction(
    container: &OwnedN4a,
    request: &NativeActionRequest<'_>,
) -> ActionResult<Prepared> {
    prepare(container, request, false)
}

pub(crate) fn predict_prepared(
    prepared: Prepared,
    request_id: &str,
    run_id: &str,
    runtime: NativeRuntime<'_>,
) -> ActionResult<NativePrediction> {
    let (prepared, replay) = replay(prepared, request_id, run_id, runtime)?;
    Ok(NativePrediction {
        replay,
        receipt: prepared.receipt,
        sample_ids: prepared.sample_ids,
    })
}

/// Prediction of an archived model, scored or not.
pub struct ModelPrediction {
    pub replay: FacetMethodsReplayOutcome,
    pub receipt: NativeActionReceipt,
    /// As in [`NativePrediction`]: the order of the record.
    pub sample_ids: Vec<String>,
    /// The names of the training classes of each target, by predicted class number. Empty when
    /// the numbers are the classes.
    pub class_labels: Vec<Vec<String>>,
    /// The points where a step of the model cuts its measured target into classes.
    pub cut_points: Option<serde_json::Value>,
    /// The targets in the order of the learned cuts.
    pub cut_targets: Option<serde_json::Value>,
    /// The displayed target names are column numbers.
    pub unnamed_targets: bool,
}

impl ModelPrediction {
    /// The signed replay, in the shape of its DAG-ML owner.
    pub fn replay_json(&self) -> serde_json::Result<serde_json::Value> {
        match &self.replay {
            FacetMethodsReplayOutcome::Predictor(replay) => serde_json::to_value(replay),
            FacetMethodsReplayOutcome::ChildRefit(replay) => serde_json::to_value(replay),
            FacetMethodsReplayOutcome::InitialRefit(replay, probabilities, warnings) => {
                let mut value = serde_json::to_value(replay)?;
                if !warnings.is_empty() {
                    value["warnings"] = warnings.as_slice().into();
                }
                if !probabilities.is_empty() {
                    value["classification_probabilities"] = serde_json::to_value(probabilities)?;
                }
                Ok(value)
            }
        }
    }
}

/// [`predict_n4a_native`], also for a model of [`produce_unscored_n4a_native`].
pub fn predict_n4a_model(
    container: &OwnedN4a,
    request: NativeActionRequest<'_>,
) -> ActionResult<ModelPrediction> {
    let prepared = prepare_prediction(container, &request)?;
    predict_prepared_model(
        prepared,
        request.request_id,
        request.run_id,
        request.runtime,
    )
}

pub(crate) fn predict_prepared_model(
    prepared: Prepared,
    request_id: &str,
    run_id: &str,
    runtime: NativeRuntime<'_>,
) -> ActionResult<ModelPrediction> {
    let (prepared, replay) = execute(prepared, request_id, run_id, runtime)?;
    let model = &prepared.snapshot.context.owner_proofs[&prepared.root_id];
    let mut cuts = None;
    let class_labels = match (model.predictor_package(), model.initial_refit_package()) {
        (Some(package), _) => {
            cuts = Some(&package.template.campaign.metadata);
            package.output_bindings[0].class_labels.clone()
        }
        (_, Some(package)) => {
            let metadata = &package.effective_plan.campaign.metadata;
            cuts = Some(metadata);
            let names = metadata.get(CLASS_LABELS_METADATA).cloned();
            serde_json::from_value(names.unwrap_or_else(|| serde_json::json!([])))
                .map_err(FacetRefusal::from)?
        }
        _ => Vec::new(),
    };
    Ok(ModelPrediction {
        replay,
        class_labels,
        cut_points: cuts.and_then(|m| m.get(CUT_POINTS)).cloned(),
        cut_targets: cuts.and_then(|m| m.get(CUT_TARGETS)).cloned(),
        unnamed_targets: cuts
            .is_some_and(|m| m.contains_key(nirs4all_io_core::public_dataset::UNNAMED_TARGETS)),
        receipt: prepared.receipt,
        sample_ids: prepared.sample_ids,
    })
}

/// Fit one fixed regressor on every training row and archive it without a score.
/// For a response that is not the predicted quantity, such as (time, event) and
/// a risk: no metric of DAG-ML compares the two, so none is written.
pub fn produce_unscored_n4a_native(
    request: NativeProduceRequest<'_>,
    prediction_names: &[String],
) -> ActionResult<OwnedN4a> {
    let value = decode_record(request.record, request.memory_budget)?;
    normalized_record(&value)?;
    configure_attested_methods_runtime(request.runtime.library, request.runtime.expected_sha256)?;
    let (package, _) = fit_unscored_pipeline(
        &value,
        request.source_id,
        request.recipe,
        Some(prediction_names),
        None,
        request.runtime.library,
        request.run_id,
    )
    .map_err(|e| NativeActionError::Producer(NativePipelineProducerError::Training(e)))?;
    compose(
        None,
        build_initial_refit_artifact_facets(&package)?,
        request.container_id,
        request.memory_budget,
        request
            .embed_training_record
            .then_some((request.record, &value)),
        vec![],
    )
}

pub fn calibrate_n4a_native(
    container: &OwnedN4a,
    request: NativeActionRequest<'_>,
    options: NativeCalibrationOptions,
    container_id: &str,
) -> ActionResult<NativeCalibration> {
    dag_ml_core::validate_conformal_coverages(&options.coverages)
        .map_err(NativeActionError::Conformal)?;
    let prepared = prepare(container, &request, true)?;
    // Refuse unsupported carry BEFORE native execution, with a genuine owner
    // export as the baseline. Do not merge, rename or drop extra owner facets.
    let before = selected_training_export(
        &prepared.snapshot,
        &prepared.root_id,
        prepared
            .outcome_id
            .as_deref()
            .ok_or_else(|| mismatch("calibration outcome absent"))?,
    )?;
    validate_carry(container, &before)?;
    let (prepared, replay) = replay(
        prepared,
        request.request_id,
        request.run_id,
        request.runtime,
    )?;
    let truth = DatasetPackageMethodsProvider::new(&prepared.package, request.source_id)
        .map_err(NativeActionError::Record)?
        .conformal_truth_by_name(&replay, &prepared.binding_id)
        .map_err(NativeActionError::Record)?;
    let fresh = calibrate_training_artifact_facets(
        &prepared.snapshot.graph,
        &prepared.snapshot.context,
        &prepared.snapshot.members,
        prepared
            .outcome_id
            .as_deref()
            .ok_or_else(|| mismatch("outcome absent"))?,
        &prepared.root_id,
        FacetCalibrationRequest {
            replay: &replay,
            binding_id: &prepared.binding_id,
            relations: &prepared.relations,
            truth,
            coverages: options.coverages,
            multi_target_policy: options.multi_target_policy,
            small_sample_policy: options.small_sample_policy,
        },
    )?;
    let container = compose(
        Some((container, &before)),
        fresh,
        container_id,
        request.memory_budget,
        None,
        vec![],
    )?;
    Ok(NativeCalibration {
        container,
        replay,
        receipt: prepared.receipt,
    })
}

fn selected_training_export(
    snapshot: &ArtifactFacetExport,
    model: &str,
    result: &str,
) -> ActionResult<ArtifactFacetExport> {
    let root = |id: &str| {
        snapshot
            .context
            .owner_proofs
            .get(id)
            .cloned()
            .ok_or_else(|| mismatch("owner root proof absent"))
    };
    Ok(build_training_proofs(root(result)?, root(model)?)?)
}

pub struct NativeProduceRequest<'a> {
    pub record: &'a [u8],
    pub source_id: &'a str,
    pub recipe: &'a NativePipelineRecipe,
    pub runtime: NativeRuntime<'a>,
    pub run_id: &'a str,
    pub container_id: &'a str,
    pub embed_training_record: bool,
    pub memory_budget: N4aMemoryBudget,
}

/// Train once via DAG/Methods and seal its complete owner export. Only this
/// byte-facing producer adds the reserved schema/relation metadata. Historical
/// NativePipeline JSON transport continues through its existing request path.
pub fn produce_n4a_native(request: NativeProduceRequest<'_>) -> ActionResult<OwnedN4a> {
    Ok(produce_n4a_native_with_view(request)?.container)
}

/// Same single fit as [`produce_n4a_native`]. The training view is retained
/// from that fit's owner result; the sealed bytes are neither reopened nor
/// revalidated and nothing is trained or replayed a second time.
pub fn produce_n4a_native_with_view(
    request: NativeProduceRequest<'_>,
) -> ActionResult<NativeProduction> {
    let value = decode_record(request.record, request.memory_budget)?;
    normalized_record(&value)?;
    // Explicit identity attestation uses the same process snapshot as replay
    // and historical training. This does not add a second native loader.
    configure_attested_methods_runtime(request.runtime.library, request.runtime.expected_sha256)?;
    let produced = train_native_pipeline_for_export(
        &value,
        request.source_id,
        request.recipe,
        request.runtime.library,
        request.run_id,
    )
    .map_err(NativeActionError::Producer)?;
    seal_training_facets(TrainingSeal {
        record: request.record,
        value: &value,
        facets: produced.facets,
        training: N4aTrainingView {
            outcome: produced.training,
            source_id: request.source_id.to_string(),
        },
        container_id: request.container_id,
        embed_training_record: request.embed_training_record,
        memory_budget: request.memory_budget,
    })
}

/// New training bytes for a stored model. Recipe and source come from the
/// validated owner package of `container`, never from the caller.
pub struct NativeRetrainRequest<'a> {
    pub mode: RetrainMode,
    /// The seed of a full training, in place of the one of the recipe.
    pub random_state: Option<u64>,
    pub record: &'a [u8],
    pub runtime: NativeRuntime<'a>,
    pub run_id: &'a str,
    pub container_id: &'a str,
    pub embed_training_record: bool,
    pub memory_budget: N4aMemoryBudget,
}

#[derive(Clone, Debug, Default)]
pub enum RetrainMode {
    /// Every step is fitted again.
    #[default]
    Full,
    /// The fitted transformers and selectors are kept. Filters and augmenters run
    /// again, and the model, or `new_model`, is fitted. `new_model` is a step in the
    /// language of the stored recipe.
    Transfer {
        new_model: Option<serde_json::Value>,
    },
}

const NEW_MODEL: &str = "new_model must be one regressor or classifier step with fixed parameters";

const SEED_OF_A_TRANSFER: &str = "`random_state` is the seed of a full training, and a transfer fits one model on all the rows: write the seed in `new_model`, or use mode full";

impl RetrainMode {
    /// The mode that a host names, with the JSON text of its new model.
    pub fn parse(
        mode: &str,
        new_model: Option<&str>,
        budget: N4aMemoryBudget,
    ) -> ActionResult<Self> {
        let refuse = |reason: &str| Err(NativeActionError::Record(reason.into()));
        match (mode, new_model) {
            ("full", None) => Ok(Self::Full),
            ("full", _) => {
                refuse("new_model needs mode transfer: a full retrain fits the stored recipe")
            }
            ("transfer", text) => Ok(Self::Transfer {
                new_model: text
                    .map(|text| parse_closed_json(text, NEW_MODEL, budget))
                    .transpose()?,
            }),
            _ => refuse("mode must be full or transfer"),
        }
    }
}

/// A new model from a stored one.
pub struct NativeRetrained {
    pub container: OwnedN4a,
    pub source_id: String,
    /// `None` for a fit without folds, which has no score.
    pub outcome: Option<TrainingOutcome>,
    /// Rows of the record that the fit did not use.
    pub warnings: Vec<String>,
}

impl NativeRetrained {
    /// The view of [`n4a_view_json`]; its outcome is null for a fit without folds.
    pub fn view_json(&self) -> Result<String, String> {
        let outcome = dag_ml_core::without_states(|| serde_json::to_value(&self.outcome))
            .map_err(|e| e.to_string())?;
        model_view_json(&self.container, outcome, &self.source_id)
    }
}

/// Fit the stored recipe on `request.record` and seal a new archive. A full retrain
/// of a model with folds goes through the producer and its native policy. A transfer,
/// or a model without folds, gives one fit of the selected configuration on every
/// training row, without a score. `container` stays immutable; the result is a new
/// model, not a continuation of the stored fit.
pub fn retrain_n4a_native(
    container: &OwnedN4a,
    request: NativeRetrainRequest<'_>,
) -> ActionResult<NativeRetrained> {
    retrain_stored(
        &read_stored_training(container, request.memory_budget)?,
        request,
    )
}

pub(crate) fn retrain_stored(
    stored: &StoredTraining,
    request: NativeRetrainRequest<'_>,
) -> ActionResult<NativeRetrained> {
    if !matches!(request.mode, RetrainMode::Transfer { .. }) {
        return retrain_rows(stored, request);
    }
    if request.random_state.is_some() {
        return Err(NativeActionError::Record(SEED_OF_A_TRANSFER.into()));
    }
    // The kept steps read the bands of their training. The new archive keeps the rows as read.
    let given = normalized_record(&decode_record(request.record, request.memory_budget)?)?;
    let (read, warnings) = stored.with_training_bands(&given)?;
    let record;
    let mut request = request;
    if read != given {
        record = serde_json::to_vec(&read).map_err(|e| NativeActionError::Record(e.to_string()))?;
        request.record = &record;
    }
    let mut made = retrain_rows(stored, request)?;
    made.warnings.extend(warnings);
    Ok(made)
}

fn retrain_rows(
    stored: &StoredTraining,
    request: NativeRetrainRequest<'_>,
) -> ActionResult<NativeRetrained> {
    let StoredRecipe::Linear(stored_recipe) = &stored.recipe else {
        return recipe_archive::retrain(stored, request);
    };
    if request.random_state.is_some() {
        let text = "`random_state` is for a recipe that is a list of steps: this one has `candidates` or `bases`";
        return Err(NativeActionError::Record(text.into()));
    }
    if let (StoredFit::Scored(_), RetrainMode::Full) = (&stored.fit, &request.mode) {
        let made = produce_n4a_native_with_view(NativeProduceRequest {
            record: request.record,
            source_id: &stored.source_id,
            recipe: stored_recipe,
            runtime: request.runtime,
            run_id: request.run_id,
            container_id: request.container_id,
            embed_training_record: request.embed_training_record,
            memory_budget: request.memory_budget,
        })?;
        return Ok(NativeRetrained {
            container: made.container,
            source_id: made.training.source_id,
            warnings: made.training.outcome.warnings.clone(),
            outcome: Some(made.training.outcome),
        });
    }
    let value = decode_record(request.record, request.memory_budget)?;
    normalized_record(&value)?;
    let (mut retrain, mut changed) = (UnscoredRetrain::default(), None);
    if let RetrainMode::Transfer { new_model } = &request.mode {
        let model =
            |step: &NativePipelineStep| matches!(step.role.as_str(), "regressor" | "classifier");
        let refused = || NativeActionError::Record(NEW_MODEL.into());
        changed = match new_model {
            Some(step) => Some(
                <NativePipelineStep as serde::Deserialize>::deserialize(step)
                    .ok()
                    .filter(model)
                    .ok_or_else(refused)?,
            ),
            None => None,
        };
        retrain = stored.transfer();
    }
    configure_attested_methods_runtime(request.runtime.library, request.runtime.expected_sha256)?;
    let mut recipe = stored_recipe.clone();
    // The other candidates have no part in a fit without folds.
    let mut model = recipe
        .steps
        .pop()
        .expect("a stored recipe ends with a model");
    model.params.extend(stored.fit.selected_params());
    let names = match changed {
        Some(_) => None,
        None => stored.prediction_names(),
    };
    recipe.steps.push(changed.unwrap_or(model));
    recipe.candidates = vec![BTreeMap::new()];
    let (package, warnings) = fit_unscored_pipeline(
        &value,
        &stored.source_id,
        &recipe,
        names.as_deref(),
        Some(retrain),
        request.runtime.library,
        request.run_id,
    )
    .map_err(|e| NativeActionError::Producer(NativePipelineProducerError::Training(e)))?;
    Ok(NativeRetrained {
        container: compose(
            None,
            build_initial_refit_artifact_facets(&package)?,
            request.container_id,
            request.memory_budget,
            request
                .embed_training_record
                .then_some((request.record, &value)),
            vec![],
        )?,
        source_id: stored.source_id.clone(),
        outcome: None,
        warnings,
    })
}

#[cfg(test)]
#[path = "../tests/fixtures/n4a_native_actions_v1/authority_controls.rs"]
mod authority_controls;

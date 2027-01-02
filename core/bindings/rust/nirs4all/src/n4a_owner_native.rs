//! Prediction and training with the model of an archive, in the attested Methods runtime.
//! IO reads the rows and DAG-ML admits and replays. `n4a_owner_portable` prepares both.
use std::collections::BTreeMap;
use std::path::Path;

use crate::methods::facets::*;
use dag_ml_core::artifact_facets::*;
use dag_ml_core::{ExternalDataPlanEnvelope, NumericView, RunId};

use crate::methods_library::configure_attested_methods_runtime;
use crate::n4a::*;
use crate::n4a_owner_portable::*;
pub use crate::n4a_owner_portable::{
    NativeActionError, NativeActionReceipt, NativeBindingReceipt, NATIVE_ACTION_FEATURES,
};
use crate::pipeline_workflow::dsl_cut_target::{CUT_POINTS, CUT_TARGETS};
use crate::pipeline_workflow::dsl_pipeline::CLASS_VALUES;
use crate::pipeline_workflow::training_dataset::UNNAMED_TARGETS;
use nirs4all_io_core::dataset::CheckedDataset;

#[path = "recipe_archive.rs"]
pub(crate) mod recipe_archive;
pub(crate) use recipe_archive::{attachment, unscored_archive};
pub use recipe_archive::{recipe_archive, recipe_record};
#[path = "fitted_model.rs"]
mod fitted_model;
pub(crate) use fitted_model::keep_trained;
pub(crate) use fitted_model::model_fields;
pub use fitted_model::{
    host_model, host_step, model_steps, predict_model, predict_request, predict_rows,
    retrain_model, retrain_request, transform_rows, LoadedModel, ModelFile, ModelSource,
};
#[cfg(not(target_arch = "wasm32"))]
pub use fitted_model::{is_external_model, predict_external};

/// Explicit runtime identity; evaluated only after all static checks.
#[derive(Clone, Copy)]
pub struct NativeRuntime<'a> {
    pub library: &'a Path,
    pub expected_sha256: &'a str,
}

pub struct NativeActionRequest<'a> {
    pub entrypoint: &'a str,
    /// The new rows.
    pub record: &'a CheckedDataset,
    pub source_id: &'a str,
    pub partition: &'a str,
    pub request_id: &'a str,
    pub run_id: &'a str,
    pub memory_budget: N4aMemoryBudget,
    pub runtime: NativeRuntime<'a>,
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

fn prepare(container: &OwnedN4a, request: &NativeActionRequest<'_>) -> ActionResult<Prepared> {
    let NativeRuntime {
        library,
        expected_sha256,
    } = request.runtime;
    prepare_action(
        container,
        &ActionInput {
            entrypoint: request.entrypoint,
            rows: request.record,
            source_id: request.source_id,
            partition: request.partition,
            memory_budget: request.memory_budget,
            runtime: &|| {
                configure_attested_methods_runtime(library, expected_sha256)?;
                Ok(())
            },
        },
    )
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
        binding_id,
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
            receipt,
            sample_ids,
        },
        result,
    ))
}
struct PreparedReplay {
    snapshot: ArtifactFacetExport,
    root_id: String,
    receipt: NativeActionReceipt,
    sample_ids: Vec<String>,
}

/// Every check of a prediction that needs no Methods runtime.
pub(crate) fn prepare_prediction(
    container: &OwnedN4a,
    request: &NativeActionRequest<'_>,
) -> ActionResult<Prepared> {
    prepare(container, request)
}

/// Prediction of an archived model, scored or not.
pub struct ModelPrediction {
    pub replay: FacetMethodsReplayOutcome,
    pub receipt: NativeActionReceipt,
    /// The rows in the order of the record.
    pub sample_ids: Vec<String>,
    /// The names of the training classes of each target, by predicted class number. Empty when
    /// the numbers are the classes.
    pub class_labels: Vec<Vec<String>>,
    /// The numbers of the training classes of each target, when they have no names.
    pub class_values: Option<serde_json::Value>,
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

/// Predict with the model of an archive, scored or not.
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
        class_values: cuts.and_then(|m| m.get(CLASS_VALUES)).cloned(),
        cut_points: cuts.and_then(|m| m.get(CUT_POINTS)).cloned(),
        cut_targets: cuts.and_then(|m| m.get(CUT_TARGETS)).cloned(),
        unnamed_targets: cuts.is_some_and(|m| m.contains_key(UNNAMED_TARGETS)),
        receipt: prepared.receipt,
        sample_ids: prepared.sample_ids,
    })
}

/// New training rows for a stored model. Recipe and source come from the
/// validated owner package of `container`, never from the caller.
pub struct NativeRetrainRequest<'a> {
    pub mode: RetrainMode,
    /// The seed of a full training or of a model alone, in place of the one of the recipe.
    pub random_state: Option<u64>,
    pub record: &'a CheckedDataset,
    pub runtime: NativeRuntime<'a>,
    pub run_id: &'a str,
    pub container_id: &'a str,
    pub memory_budget: N4aMemoryBudget,
}

#[derive(Clone, Debug, Default)]
pub enum RetrainMode {
    /// Every step is fitted again.
    #[default]
    Full,
    /// The steps and the parameters of the model alone are fitted again, without the variants and
    /// the search of its recipe.
    Model,
    /// The fitted transformers and selectors are kept. Filters and augmenters run
    /// again, and the model, or `new_model`, is fitted. `new_model` is a step in the
    /// language of the stored recipe.
    Transfer {
        new_model: Option<serde_json::Value>,
    },
}

pub(super) const NEW_MODEL: &str = "new_model must be one model with fixed parameters";

const SEED_OF_A_TRANSFER: &str = "`random_state` is the seed of a training with mode full or model, and a transfer fits one model on all the rows: write the seed in `new_model`, or use another mode";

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
            ("model", None) => Ok(Self::Model),
            ("model", _) => {
                refuse("new_model needs mode transfer: mode model fits the steps of this model")
            }
            ("transfer", text) => Ok(Self::Transfer {
                new_model: text
                    .map(|text| parse_closed_json(text, NEW_MODEL, budget))
                    .transpose()?,
            }),
            _ => refuse("mode must be full, model or transfer"),
        }
    }
}

/// A new model from a stored one.
pub struct NativeRetrained {
    /// The file of a fit without folds, which has no score. `None` for a full training: its models
    /// are in `run`.
    pub container: Option<OwnedN4a>,
    pub source_id: String,
    /// The results of a full training.
    pub run: Option<crate::run_output::RunOutput>,
    /// Rows of the record that the fit did not use, and what the file of the first model left out.
    pub warnings: Vec<String>,
}

impl NativeRetrained {
    /// The file of the new model.
    pub fn file(self) -> ActionResult<OwnedN4a> {
        match (self.container, self.run) {
            (None, Some(run)) => {
                let model = run.model(None).map_err(NativeActionError::Record)?;
                recipe_archive(&model, N4aMemoryBudget::host_allocator())
            }
            (made, _) => Ok(made.expect("a fit without folds has its file")),
        }
    }
}

/// Train the stored recipe on `request.record`. A full retrain, or a new training of this model
/// alone, runs it as the first time. A transfer gives one fit of the selected configuration on
/// every training row, without a score, and a new archive. `container` stays immutable.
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
        return recipe_archive::retrain(stored, request);
    }
    if request.random_state.is_some() {
        return Err(NativeActionError::Record(SEED_OF_A_TRANSFER.into()));
    }
    // The kept steps read the bands of their training. The new archive keeps the rows as read.
    let (rows, warnings) = stored.with_training_bands(request.record)?;
    let request = NativeRetrainRequest {
        record: &rows,
        ..request
    };
    let mut made = recipe_archive::retrain(stored, request)?;
    made.warnings.extend(warnings);
    Ok(made)
}

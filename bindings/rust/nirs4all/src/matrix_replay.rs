//! Shared target-free numeric replay for native and browser hosts.
use std::sync::Arc;

use super::*;
use crate::methods::MethodsCohort;
/// Typed current-cohort input accepted by the callback-free DAG-ML replay.
pub struct MethodsArchivePredictRequest {
    pub request: TrainingReplayRequest,
    pub data_envelopes: BTreeMap<String, ExternalDataPlanEnvelope>,
    pub methods_inputs: BTreeMap<String, NumericView>,
    pub methods_library_path: PathBuf,
    pub outcome_id: String,
    pub run_id: RunId,
    pub warnings: Vec<String>,
    pub diagnostics: BTreeMap<String, serde_json::Value>,
}

/// Closed product input for one X-only, Methods-backed Archive V2 prediction.
///
/// Core derives the signed DAG-ML replay request, relation authority, external
/// data envelopes and Methods datasets from these host values. Callers cannot
/// inject a fit/refit phase, target values, controller callbacks, artifact
/// handles or a fallback engine.
#[derive(Clone)]
pub struct MethodsArchiveMatrixPredictRequest {
    pub sample_ids: Vec<String>,
    pub x: Vec<Vec<f64>>,
    pub expected_target_names: Vec<String>,
    pub methods_library_path: PathBuf,
    pub methods_library_sha256: String,
    pub request_id: String,
    pub outcome_id: String,
    pub run_id: RunId,
    pub warnings: Vec<String>,
    pub diagnostics: BTreeMap<String, serde_json::Value>,
}

pub(crate) struct MethodsArchiveMatrixPredictComposition {
    pub(crate) input: MethodsArchivePredictRequest,
    pub(super) sample_ids: Vec<SampleId>,
    pub(super) target_names: Vec<String>,
    pub(super) output_binding_id: String,
}

/// Fail-closed error at the aggregate composition boundary.
#[derive(Debug)]
pub struct NativeMethodsReplayError(pub(super) String);

impl fmt::Display for NativeMethodsReplayError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl std::error::Error for NativeMethodsReplayError {}

pub(super) fn replay_error(detail: impl std::fmt::Display) -> NativeMethodsReplayError {
    NativeMethodsReplayError(detail.to_string())
}

pub(crate) fn matrix_from_rows(
    rows: Vec<Vec<f64>>,
    label: &str,
) -> Result<NumericMatrix, NativeMethodsReplayError> {
    let row_count = rows.len();
    let columns = rows.first().map(Vec::len).unwrap_or(0);
    if row_count == 0 || columns == 0 || rows.iter().any(|row| row.len() != columns) {
        return Err(replay_error(format!(
            "DAG-ML rejected {label}: expected a non-empty rectangular matrix"
        )));
    }
    Ok(NumericMatrix {
        values: rows.into_iter().flatten().collect(),
        rows: row_count,
        cols: columns,
    })
}

pub(super) fn require_exactly_one_matrix_data_requirement(
    count: usize,
) -> Result<(), NativeMethodsReplayError> {
    if count != 1 {
        return Err(replay_error(format!(
            "Archive V2 matrix prediction requires exactly one external data requirement, got {count}"
        )));
    }
    Ok(())
}

pub(crate) fn compose_methods_archive_matrix_predict(
    package: &PortablePredictorPackage,
    input: MethodsArchiveMatrixPredictRequest,
) -> Result<MethodsArchiveMatrixPredictComposition, NativeMethodsReplayError> {
    package.validate().map_err(|error| {
        replay_error(format!("DAG-ML rejected Core Archive V2 package: {error}"))
    })?;
    let targets = package.output_bindings.first().map(|b| &b.target_names);
    if let Some(targets) = targets.filter(|names| **names != input.expected_target_names) {
        return Err(replay_error(format!(
            "Archive V2 target order mismatch: expected {:?}, package binds {targets:?}",
            input.expected_target_names
        )));
    }
    let x = matrix_from_rows(input.x, "Archive V2 matrix prediction X")?;
    x.validate_features("Archive V2 matrix prediction X")
        .map_err(|error| replay_error(format!("DAG-ML rejected prediction X: {error}")))?;
    let rows = MatrixRows {
        sample_ids: input.sample_ids,
        units: None,
        groups: None,
        x,
        metadata: None,
        target_names: None,
        request_id: input.request_id,
        recorded: true,
        numbered_rows: false,
    };
    let cohort = matrix_cohort(package, rows, false)?;
    let binding = &package.output_bindings[0];
    let methods_inputs = cohort.inputs.into_iter();
    let methods_inputs = methods_inputs
        .map(|(key, rows)| (key, Arc::unwrap_or_clone(rows)))
        .collect::<BTreeMap<_, _>>();
    let sample_ids = methods_inputs.values().next();
    let sample_ids = sample_ids.map(|rows| rows.sample_ids.clone());
    Ok(MethodsArchiveMatrixPredictComposition {
        input: MethodsArchivePredictRequest {
            request: cohort.request,
            data_envelopes: cohort.envelopes,
            methods_inputs,
            methods_library_path: input.methods_library_path,
            outcome_id: input.outcome_id,
            run_id: input.run_id,
            warnings: input.warnings,
            diagnostics: input.diagnostics,
        },
        sample_ids: sample_ids.unwrap_or_default(),
        target_names: binding.target_names.clone(),
        output_binding_id: binding.binding_id.clone(),
    })
}

/// New rows of one feature matrix.
pub(crate) struct MatrixRows<'a> {
    pub sample_ids: Vec<String>,
    /// The independent unit of each row.
    pub units: Option<Vec<String>>,
    /// The group of each row, for a model that reads it.
    pub groups: Option<Vec<String>>,
    pub x: NumericMatrix,
    /// The text columns that a branch reads.
    pub metadata: Option<&'a serde_json::Value>,
    /// The targets of the model, when they are not those of its output.
    pub target_names: Option<Vec<String>>,
    pub request_id: String,
    /// The caller keeps the signed record, which names the content of the matrix.
    pub recorded: bool,
    /// Whether nobody named the rows.
    pub numbered_rows: bool,
}

/// Sample names shared by prediction and fitted model profiles.
pub(crate) fn matrix_sample_ids(
    names: Vec<String>,
    count: usize,
) -> Result<Vec<SampleId>, NativeMethodsReplayError> {
    let sample_ids = names
        .into_iter()
        .map(SampleId::new)
        .collect::<dag_ml_core::Result<Vec<_>>>()
        .map_err(|error| replay_error(format!("DAG-ML rejected prediction sample ids: {error}")))?;
    if sample_ids.len() != sample_ids.iter().collect::<BTreeSet<_>>().len() {
        return Err(replay_error(
            "Archive V2 matrix prediction sample ids must be unique",
        ));
    }
    if count != sample_ids.len() {
        return Err(replay_error(format!(
            "Archive V2 matrix prediction has {} sample ids for {} X rows",
            sample_ids.len(),
            count
        )));
    }
    Ok(sample_ids)
}

/// The rows of a matrix under each data requirement of a validated package.
pub(crate) fn matrix_cohort(
    package: &PortablePredictorPackage,
    rows: MatrixRows<'_>,
    product_pipeline: bool,
) -> Result<MethodsCohort, NativeMethodsReplayError> {
    let [binding] = package.output_bindings.as_slice() else {
        return Err(replay_error(
            "Archive V2 matrix prediction requires exactly one output binding",
        ));
    };
    if binding.prediction_source != PredictionSource::FinalRefit
        || (binding.prediction_kind != PredictionKind::RegressionPoint
            && !(product_pipeline && binding.prediction_kind == PredictionKind::ClassLabel))
    {
        return Err(replay_error(
            "Archive V2 matrix prediction requires one final-refit regression-point binding",
        ));
    }
    let x = rows.x;
    let sample_ids = matrix_sample_ids(rows.sample_ids, x.rows)?;

    let columns = serde_json::json!({ "metadata": rows.metadata });
    let relations = SampleRelationSet {
        records: sample_ids
            .iter()
            .enumerate()
            .map(|(row, sample_id)| {
                let observation_id = ObservationId::new(sample_id.as_str()).map_err(|error| {
                    replay_error(format!(
                        "DAG-ML rejected prediction observation id: {error}"
                    ))
                })?;
                let mut relation = SampleRelation::new(observation_id, sample_id.clone());
                relation.metadata =
                    nirs4all_io_core::public_dataset::metadata_row(&columns, row).collect();
                if let Some(groups) = &rows.groups {
                    let group =
                        dag_ml_core::GroupId::new(groups[row].as_str()).map_err(|error| {
                            replay_error(format!(
                                "DAG-ML rejected a group of the new rows: {error}"
                            ))
                        })?;
                    relation.group_id = Some(group);
                }
                if let Some(units) = &rows.units {
                    let unit = serde_json::json!(units[row]);
                    let name = dag_ml_core::INDEPENDENT_UNIT_KEY.into();
                    relation.metadata.insert(name, unit);
                }
                Ok(relation)
            })
            .collect::<Result<Vec<_>, NativeMethodsReplayError>>()?,
    };
    // The fingerprint validates the relations.
    let relation_fingerprint = relations.fingerprint().map_err(|error| {
        replay_error(format!(
            "DAG-ML rejected prediction relation authority: {error}"
        ))
    })?;
    let content = rows
        .recorded
        .then(|| numeric_predict_feature_content_fingerprint(&x));
    let data_content_fingerprint = content.transpose().map_err(|error| {
        replay_error(format!(
            "DAG-ML could not fingerprint prediction X: {error}"
        ))
    })?;

    let requirements = &package.execution_bundle.data_requirements;
    // A stack, and a DSL recipe with branches, read one feature source at several nodes.
    let metadata = &package.template.campaign.metadata;
    if product_pipeline
        && (metadata.contains_key("native_stack_recipe")
            || metadata.contains_key(dag_ml_core::DSL_TRAINING_RECIPE_METADATA_KEY))
    {
        let first = requirements
            .first()
            .ok_or_else(|| replay_error("pipeline lacks data requirements"))?;
        if requirements.iter().any(|r| {
            r.schema_fingerprint != first.schema_fingerprint
                || r.plan_fingerprint != first.plan_fingerprint
                || r.feature_set_id != first.feature_set_id
                || r.output_representation != first.output_representation
        }) {
            return Err(replay_error(
                "pipeline requires one shared numeric feature source",
            ));
        }
    } else {
        require_exactly_one_matrix_data_requirement(requirements.len())?;
    }
    let requirement = &requirements[0];
    let mut envelopes = BTreeMap::new();
    let mut inputs = BTreeMap::new();
    requirement.validate().map_err(|error| {
        replay_error(format!(
            "DAG-ML rejected Archive V2 data requirement: {error}"
        ))
    })?;
    if requirement.output_representation != "tabular_numeric" {
        return Err(replay_error(format!(
            "Archive V2 matrix prediction does not support requirement `{}` representation `{}`",
            requirement.key(),
            requirement.output_representation
        )));
    }
    let envelope = ExternalDataPlanEnvelope {
        schema_version: EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION_V1,
        schema_fingerprint: requirement.schema_fingerprint.clone(),
        plan_fingerprint: requirement.plan_fingerprint.clone(),
        relation_fingerprint: Some(relation_fingerprint),
        data_content_fingerprint,
        target_content_fingerprint: None,
        coordinator_relations: Some(relations),
        predict_cohort: None,
    };
    let dataset = Arc::new(NumericView {
        y_validity_masks: None,
        sample_ids,
        x,
        y: None,
        target_names: rows
            .target_names
            .unwrap_or_else(|| binding.target_names.clone()),
    });
    for requirement in requirements {
        envelopes.insert(requirement.key(), envelope.clone());
        inputs.insert(requirement.key(), dataset.clone());
    }

    let mut request = TrainingReplayRequest {
        schema_version: TRAINING_REPLAY_REQUEST_SCHEMA_VERSION,
        request_id: rows.request_id,
        source_outcome_fingerprint: package.training_outcome.outcome_fingerprint.clone(),
        phase: Phase::Predict,
        data_envelope_keys: envelopes.keys().cloned().collect(),
        output_binding_ids: vec![binding.binding_id.clone()],
        request_fingerprint: String::new(),
    };
    request.request_fingerprint = request.compute_fingerprint().map_err(|error| {
        replay_error(format!(
            "DAG-ML could not sign the derived replay request: {error}"
        ))
    })?;
    Ok(MethodsCohort {
        request,
        envelopes,
        inputs,
        numbered_rows: rows.numbered_rows,
    })
}

pub(super) fn validate_methods_replay_inputs(
    request: &TrainingReplayRequest,
    envelopes: &BTreeMap<String, ExternalDataPlanEnvelope>,
    inputs: &BTreeMap<String, NumericView>,
) -> Result<(), NativeMethodsReplayError> {
    request
        .validate()
        .map_err(|error| replay_error(format!("DAG-ML rejected replay request: {error}")))?;
    if request.phase != Phase::Predict {
        return Err(replay_error(
            "DAG-ML rejected replay request: callback-free Methods package replay supports PREDICT only",
        ));
    }
    for (key, envelope) in envelopes {
        envelope.validate().map_err(|error| {
            replay_error(format!(
                "DAG-ML rejected Methods replay envelope `{key}`: {error}"
            ))
        })?;
        if envelope.target_content_fingerprint.is_some() {
            return Err(replay_error(
                "Methods PREDICT envelope must not bind target values",
            ));
        }
    }
    for (key, dataset) in inputs {
        if dataset.y.is_some() {
            return Err(replay_error(format!(
                "Methods PREDICT input `{key}` must not contain target values"
            )));
        }
        dataset
            .validate(&format!("native Methods replay input `{key}`"), false)
            .map_err(|error| replay_error(format!("DAG-ML rejected Methods input: {error}")))?;
    }
    Ok(())
}

pub(crate) fn replay_methods_predictor_package(
    package: &PortablePredictorPackage,
    input: MethodsArchivePredictRequest,
) -> Result<TrainingReplayOutcome, NativeMethodsReplayError> {
    // Keep structural/package/request/input validation ahead of process-global
    // libn4m configuration. Cross-contract scheduling and native state hydration
    // remain DAG-ML-owned below.
    package.validate().map_err(|error| {
        replay_error(format!("DAG-ML rejected Core Archive V2 package: {error}"))
    })?;
    validate_methods_replay_inputs(&input.request, &input.data_envelopes, &input.methods_inputs)?;
    let runtime =
        configure_methods_runtime_for_source(&input.methods_library_path).map_err(replay_error)?;
    execute_loaded_methods_predictor_replay(MethodsPortablePredictorReplayInput {
        package,
        request: &input.request,
        data_envelopes: &input.data_envelopes,
        methods_inputs: &input.methods_inputs,
        runtime,
        outcome_id: input.outcome_id,
        run_id: input.run_id,
        warnings: input.warnings,
        diagnostics: input.diagnostics,
    })
    .map_err(|error| NativeMethodsReplayError(format!("DAG-ML Methods replay failed: {error}")))
}

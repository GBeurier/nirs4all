//! New rows without targets, as a fitted model reads them, for the program and for a page.
use std::sync::Arc;

use super::*;
use crate::methods::MethodsCohort;
use dag_ml_core::training::PredictionSource;
use dag_ml_data_crate::Codes;
use indexmap::IndexMap;
use nirs4all_io_core::dataset::Column;

/// A refusal of the library of Methods, or of the rows given to a fitted model.
#[derive(Debug)]
pub struct MethodsError(pub(super) String);

impl fmt::Display for MethodsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl std::error::Error for MethodsError {}

pub(super) fn methods_error(detail: impl std::fmt::Display) -> MethodsError {
    MethodsError(detail.to_string())
}

pub(crate) fn matrix_from_rows(
    rows: Vec<Vec<f64>>,
    label: &str,
) -> Result<NumericMatrix, MethodsError> {
    let row_count = rows.len();
    let columns = rows.first().map(Vec::len).unwrap_or(0);
    if row_count == 0 || columns == 0 || rows.iter().any(|row| row.len() != columns) {
        return Err(methods_error(format!(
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
) -> Result<(), MethodsError> {
    if count != 1 {
        return Err(methods_error(format!(
            "a prediction from a matrix needs one data requirement, got {count}"
        )));
    }
    Ok(())
}

/// New rows of one feature matrix.
pub(crate) struct MatrixRows {
    pub sample_ids: Vec<String>,
    /// The independent unit of each row.
    pub units: Option<Vec<String>>,
    /// The group of each row, for a model that reads it.
    pub groups: Option<Vec<String>>,
    pub x: NumericMatrix,
    /// The columns that a branch reads, as texts.
    pub metadata: IndexMap<String, Column>,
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
) -> Result<Vec<SampleId>, MethodsError> {
    let sample_ids = names
        .into_iter()
        .map(SampleId::new)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| {
            methods_error(format!("DAG-ML rejected prediction sample ids: {error}"))
        })?;
    if sample_ids.len() != sample_ids.iter().collect::<BTreeSet<_>>().len() {
        return Err(methods_error(
            "the sample ids of a prediction must be unique",
        ));
    }
    if count != sample_ids.len() {
        return Err(methods_error(format!(
            "the prediction has {} sample ids for {} X rows",
            sample_ids.len(),
            count
        )));
    }
    Ok(sample_ids)
}

/// The rows of a matrix under each data requirement of a validated package.
pub(crate) fn matrix_cohort(
    package: &PortablePredictorPackage,
    rows: MatrixRows,
    product_pipeline: bool,
) -> Result<MethodsCohort, MethodsError> {
    let [binding] = package.output_bindings.as_slice() else {
        return Err(methods_error("a prediction from a matrix needs one output"));
    };
    // The final model, or those of the folds of a run without a refit.
    let fitted = [PredictionSource::FinalRefit, PredictionSource::CvEnsemble];
    if !fitted.contains(&binding.prediction_source)
        || (binding.prediction_kind != PredictionKind::RegressionPoint
            && !(product_pipeline && binding.prediction_kind == PredictionKind::ClassLabel))
    {
        return Err(methods_error(
            "a prediction from a matrix needs a fitted model that gives values or classes",
        ));
    }
    let x = rows.x;
    let sample_ids = matrix_sample_ids(rows.sample_ids, x.rows)?;

    let columns = rows.metadata.iter();
    let columns = columns.map(|(name, cells)| (name, cells.texts()));
    let columns = columns.collect::<Vec<(&String, Codes)>>();
    let relations = Shared::from(SampleRelationSet {
        records: sample_ids
            .iter()
            .enumerate()
            .map(|(row, sample_id)| {
                let observation_id = ObservationId::new(sample_id.as_str()).map_err(|error| {
                    methods_error(format!(
                        "DAG-ML rejected prediction observation id: {error}"
                    ))
                })?;
                let mut relation = SampleRelation::new(observation_id, sample_id.clone());
                let cells = columns.iter();
                let cells = cells.map(|(name, texts)| ((*name).clone(), texts.text(row).into()));
                relation.metadata = cells.collect();
                if let Some(groups) = &rows.groups {
                    let group =
                        dag_ml_core::GroupId::new(groups[row].as_str()).map_err(|error| {
                            methods_error(format!(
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
            .collect::<Result<Vec<_>, MethodsError>>()?,
    });
    // The fingerprint validates the relations.
    let relation_fingerprint = relations.fingerprint().map_err(|error| {
        methods_error(format!(
            "DAG-ML rejected prediction relation authority: {error}"
        ))
    })?;
    let content = rows
        .recorded
        .then(|| numeric_predict_feature_content_fingerprint(&x));
    let data_content_fingerprint = content.transpose().map_err(|error| {
        methods_error(format!(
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
            .ok_or_else(|| methods_error("pipeline lacks data requirements"))?;
        if requirements.iter().any(|r| {
            r.schema_fingerprint != first.schema_fingerprint
                || r.plan_fingerprint != first.plan_fingerprint
                || r.feature_set_id != first.feature_set_id
                || r.output_representation != first.output_representation
        }) {
            return Err(methods_error(
                "pipeline requires one shared numeric feature source",
            ));
        }
    } else {
        require_exactly_one_matrix_data_requirement(requirements.len())?;
    }
    let requirement = &requirements[0];
    let mut envelopes = BTreeMap::new();
    let mut inputs = BTreeMap::new();
    requirement
        .validate()
        .map_err(|error| methods_error(format!("DAG-ML rejected the data requirement: {error}")))?;
    if requirement.output_representation != "tabular_numeric" {
        return Err(methods_error(format!(
            "a prediction from a matrix does not read requirement `{}` representation `{}`",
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
        methods_error(format!(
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

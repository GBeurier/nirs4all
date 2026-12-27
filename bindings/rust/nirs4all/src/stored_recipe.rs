//! The recipe of a stored model: the linear one of `n4a-produce`, or one in the DAG-ML DSL.
//! The archive has the same members for both. A DSL recipe can read its source at several
//! steps, and its model can hold states that a host wrote.
use super::io_package_provider::{bind_reference_source, DatasetPackageMethodsProvider};
use super::*;
use crate::methods_contracts::{
    NativePipelineStep, METHODS_ESTIMATOR_FIT_INPUTS_PARAM, READ_SOURCES,
};
use crate::native_pipeline_contract::DSL_PIPELINE_SCHEMA;
use crate::pipeline_workflow::dsl_cut_target::CUT_POINTS;
use crate::pipeline_workflow::dsl_pipeline::LEARNED_TASK;
use crate::pipeline_workflow::dsl_rows::{unplaced_rows, EXCLUDED_ROWS};
use crate::pipeline_workflow::dsl_task::write_task;
use crate::run_states::trained_record;
use dag_ml_core::{
    BundleDataRequirement, CampaignSpec, DataBinding, DslTrainingRecipe, GraphSpec,
    TrainingDataIdentity, TrainingTask, DSL_TRAINING_RECIPE_METADATA_KEY,
};
use nirs4all_io_core::training_record::{cut_targets, is_task_undeclared};

/// The DSL recipe in an archive.
pub(crate) const RECIPE_MEMBER: &str = "recipe.json";
const LINEAR_RECIPE: &str = "native_pipeline_recipe";

pub(crate) enum StoredRecipe {
    Linear(NativePipelineRecipe),
    /// As the user wrote it. The campaign signs `1.0` as `1`, which a host can read as
    /// another setting.
    Dsl(Value),
}

impl StoredRecipe {
    pub(crate) fn of(campaign: &CampaignSpec) -> ActionResult<Self> {
        if let Some(recipe) = campaign.metadata.get(DSL_TRAINING_RECIPE_METADATA_KEY) {
            return Ok(Self::Dsl(recipe.clone()));
        }
        let recipe = campaign
            .metadata
            .get(LINEAR_RECIPE)
            .ok_or_else(|| unsupported("canonical linear pipeline recipe required"))?;
        let recipe = serde_json::from_value(recipe.clone()).map_err(FacetRefusal::from)?;
        Ok(Self::Linear(recipe))
    }

    /// The recipe of the member `recipe.json`, which must be the one that the campaign signs.
    pub(crate) fn with_written(self, member: Option<&[u8]>) -> ActionResult<Self> {
        let Self::Dsl(signed) = self else {
            return Ok(self);
        };
        let bytes = member.ok_or_else(|| mismatch("the member `recipe.json` is absent"))?;
        let recipe: DslTrainingRecipe =
            serde_json::from_slice(bytes).map_err(FacetRefusal::from)?;
        if recipe.signed_value()? != signed {
            return Err(mismatch("`recipe.json` differs from the signed recipe"));
        }
        Ok(Self::Dsl(json!(recipe)))
    }

    /// The profile of a portable plan has the linear recipe only.
    pub(crate) fn linear(&self) -> ActionResult<&NativePipelineRecipe> {
        match self {
            Self::Linear(recipe) => Ok(recipe),
            Self::Dsl(_) => Err(unsupported("canonical linear pipeline recipe required")),
        }
    }

    /// What the model reads: the steps of a DSL recipe read one source, with one schema.
    pub(crate) fn requirement<'a>(
        &self,
        requirements: &'a [BundleDataRequirement],
    ) -> ActionResult<&'a BundleDataRequirement> {
        let refused = || unsupported("exactly one native data requirement");
        let (first, others) = requirements.split_first().ok_or_else(refused)?;
        let same = |other: &BundleDataRequirement| {
            other.schema_fingerprint == first.schema_fingerprint
                && other.plan_fingerprint == first.plan_fingerprint
                && other.relation_fingerprint == first.relation_fingerprint
                && other.feature_set_id == first.feature_set_id
                && other.output_representation == first.output_representation
        };
        let shared = matches!(self, Self::Dsl(_)) && others.iter().all(same);
        if others.is_empty() || shared {
            Ok(first)
        } else {
            Err(refused())
        }
    }

    /// The data bindings of the model, and the one source that they name.
    pub(crate) fn bindings<'a>(
        &self,
        campaign: &'a CampaignSpec,
    ) -> ActionResult<(Vec<&'a DataBinding>, &'a String)> {
        let refused = || unsupported("single source native pipeline");
        let bindings = campaign.data_bindings.values().flatten();
        let bindings = bindings.collect::<Vec<_>>();
        let (first, others) = bindings.split_first().ok_or_else(refused)?;
        let [source] = first.source_ids.as_slice() else {
            return Err(refused());
        };
        let alone = others.is_empty() || matches!(self, Self::Dsl(_));
        if !alone || others.iter().any(|b| b.source_ids != first.source_ids) {
            return Err(refused());
        }
        Ok((bindings, source))
    }

    /// The recipe, with what the rows of its model must have: its source, or its sources and
    /// repetitions.
    pub(crate) fn config(&self, campaign: &CampaignSpec, source_id: &str) -> Value {
        let metadata = &campaign.metadata;
        let read = metadata.get(READ_SOURCES).cloned();
        let mut config = read.unwrap_or_else(|| json!({"source_id": source_id}));
        config["pipeline"] = match self {
            Self::Linear(_) => metadata[LINEAR_RECIPE].clone(),
            Self::Dsl(recipe) => recipe.clone(),
        };
        config
    }

    /// The training record with the target that the model learned: the task that the recipe
    /// decided, and the classes that it cut.
    pub(crate) fn with_learned_target<'a>(
        &self,
        campaign: &CampaignSpec,
        record: Cow<'a, Value>,
    ) -> ActionResult<Cow<'a, Value>> {
        let cut = campaign.metadata.get(CUT_POINTS);
        let task = campaign.metadata.get(LEARNED_TASK);
        let task = task.filter(|_| is_task_undeclared(&record));
        if cut.is_none() && task.is_none() {
            return Ok(record);
        }
        let mut record = record.into_owned();
        let refused = NativeActionError::Record;
        if let Some(task) = task {
            // The step cuts measured values.
            let task = match cut {
                Some(_) => TrainingTask::Regression,
                None => serde_json::from_value(task.clone()).map_err(FacetRefusal::from)?,
            };
            write_task(&mut record, task, &mut Vec::new()).map_err(refused)?;
        }
        if let Some(points) = cut {
            let points: Vec<_> =
                serde_json::from_value(points.clone()).map_err(FacetRefusal::from)?;
            cut_targets(&mut record, &points).map_err(refused)?;
        }
        Ok(Cow::Owned(record))
    }

    /// The envelope of the run that made this model.
    pub(crate) fn record(
        &self,
        package: &PortablePredictorPackage,
        outcome: &TrainingOutcome,
        source_id: &str,
    ) -> Value {
        let schema = match self {
            Self::Linear(_) => "nirs4all.native-pipeline.v1",
            Self::Dsl(_) => DSL_PIPELINE_SCHEMA,
        };
        let config = self.config(&package.template.campaign, source_id);
        trained_record(schema, config, outcome, Some(package))
    }

    /// The fit inputs of every step, in the type that binds them to a dataset.
    fn fit_inputs(&self, graph: &GraphSpec) -> ActionResult<NativePipelineRecipe> {
        if let Self::Linear(recipe) = self {
            return Ok(recipe.clone());
        }
        let nodes = graph.nodes.iter();
        let inputs = nodes.filter_map(|node| node.params.get(METHODS_ESTIMATOR_FIT_INPUTS_PARAM));
        let steps = inputs.map(|inputs| {
            Ok(NativePipelineStep {
                fit_inputs: serde_json::from_value(inputs.clone())?,
                ..NativePipelineStep::default()
            })
        });
        let steps: serde_json::Result<_> = steps.collect();
        Ok(NativePipelineRecipe {
            steps: steps.map_err(FacetRefusal::from)?,
            candidates: Vec::new(),
        })
    }

    /// Whether a step was fitted against a second source of the training record.
    pub(crate) fn reads_reference(&self, graph: &GraphSpec) -> ActionResult<bool> {
        let reference = self.fit_inputs(graph)?.target_source();
        Ok(reference.map_err(NativeActionError::Record)?.is_some())
    }

    /// The identities that training on `record` gives to these bindings.
    pub(crate) fn data_identities(
        &self,
        (graph, campaign): (&GraphSpec, &CampaignSpec),
        bindings: &[&DataBinding],
        dataset: &DatasetPackage,
        record: &Value,
        source_id: &str,
        trained: Option<&SampleRelationSet>,
    ) -> ActionResult<Vec<TrainingDataIdentity>> {
        let provider = match self {
            Self::Linear(recipe) => {
                DatasetPackageMethodsProvider::for_recipe(dataset, record, source_id, recipe)
            }
            Self::Dsl(recipe) => {
                let steps = self.fit_inputs(graph)?;
                let recipe = serde_json::from_value(recipe.clone()).map_err(FacetRefusal::from)?;
                let unplaced = unplaced_rows(record, &recipe);
                let mut unplaced = unplaced.map_err(NativeActionError::Record)?;
                if let Some(excluded) = campaign.metadata.get(EXCLUDED_ROWS) {
                    let excluded: BTreeMap<_, _> =
                        serde_json::from_value(excluded.clone()).map_err(FacetRefusal::from)?;
                    unplaced.training.extend(excluded);
                }
                let classes = Some(dataset.task_type == "classification");
                bind_reference_source(dataset, record, source_id, &steps, None)
                    .and_then(|operands| {
                        DatasetPackageMethodsProvider::for_operation(
                            dataset, source_id, classes, true, operands,
                        )
                    })
                    .and_then(|provider| provider.without_rows(dataset, &unplaced.training))
                    .and_then(|provider| provider.with_test_rows(&unplaced.test))
            }
        };
        let mut provider = provider.map_err(NativeActionError::Record)?;
        if let Some(trained) = trained {
            // A transfer can leave rows of the record out.
            let rows = trained.records.iter().map(|row| row.sample_id.clone());
            let kept = provider.keep_rows(&rows.collect());
            kept.map_err(NativeActionError::Record)?;
        }
        let envelope = provider.external_envelope();
        let identities = bindings.iter();
        let identities =
            identities.map(|b| TrainingDataIdentity::from_binding_envelope(b, envelope));
        Ok(identities.collect::<dag_ml_core::Result<_>>()?)
    }
}

//! The recipe of a stored model. It can read its source at several steps, and its model can hold
//! states that a host wrote.
use super::*;
use crate::methods_contracts::READ_SOURCES;
use crate::native_pipeline_contract::DSL_PIPELINE_SCHEMA;
use crate::pipeline_workflow::dsl_cut_target::{cut_as_learned, CUT_POINTS};
use crate::pipeline_workflow::dsl_pipeline::LEARNED_TASK;
use crate::pipeline_workflow::dsl_task::write_task;
use crate::run_states::trained_record;
use dag_ml_core::{
    BundleDataRequirement, CampaignSpec, DataBinding, DslTrainingRecipe, TrainingTask,
    DSL_TRAINING_RECIPE_METADATA_KEY,
};
use nirs4all_io_core::training_record::is_task_undeclared;

/// The DSL recipe in an archive.
pub(crate) const RECIPE_MEMBER: &str = "recipe.json";
/// The recipe as the user wrote it. The campaign signs `1.0` as `1`, which a host can read as
/// another setting.
pub(crate) struct StoredRecipe(pub(crate) Value);

impl StoredRecipe {
    pub(crate) fn of(campaign: &CampaignSpec) -> ActionResult<Self> {
        let recipe = campaign.metadata.get(DSL_TRAINING_RECIPE_METADATA_KEY);
        let recipe = recipe.ok_or_else(|| unsupported("the recipe of the model is absent"))?;
        Ok(Self(recipe.clone()))
    }

    /// The recipe of the member `recipe.json`, which must be the one that the campaign signs.
    pub(crate) fn with_written(self, member: Option<&[u8]>) -> ActionResult<Self> {
        let bytes = member.ok_or_else(|| mismatch("the member `recipe.json` is absent"))?;
        let recipe: DslTrainingRecipe =
            serde_json::from_slice(bytes).map_err(FacetRefusal::from)?;
        if recipe.signed_value()? != self.0 {
            return Err(mismatch("`recipe.json` differs from the signed recipe"));
        }
        Ok(Self(json!(recipe)))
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
        if others.iter().all(same) {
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
        if others.iter().any(|b| b.source_ids != first.source_ids) {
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
        config["pipeline"] = self.0.clone();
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
        cut_as_learned(&mut record, &campaign.metadata).map_err(refused)?;
        Ok(Cow::Owned(record))
    }

    /// The envelope of the run that made this model.
    pub(crate) fn record(
        &self,
        package: &PortablePredictorPackage,
        outcome: &TrainingOutcome,
        source_id: &str,
    ) -> Value {
        let config = self.config(&package.template.campaign, source_id);
        trained_record(DSL_PIPELINE_SCHEMA, config, outcome, Some(package))
    }
}

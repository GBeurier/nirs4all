//! What a call of `run` gives: the fitted models, and the results of each recipe on each dataset.
use std::sync::Arc;

use dag_ml_core::{without_states, GraphSpec, NodeId};
use dag_ml_results::store::{Model, RunStore};
use serde::Deserialize;
use serde_json::Value;

use crate::ask::{CallSelection, Results};
use crate::pipeline_workflow::dsl_unscored::ARCHIVE;
use crate::run_models::models_of;

/// The answer of a run. The languages hold it, or read the folder that [`crate::run_folder`]
/// writes of it.
#[derive(Clone, Debug)]
pub struct RunOutput {
    /// The recipe with its fitted models. For several recipes, the record of each one in `runs`.
    pub record: Value,
    /// The results of each recipe on each dataset. A recipe without a model has none.
    pub stores: Vec<Arc<RunStore>>,
}

/// The records of the runs of an answer: those of `runs`, or the record itself.
pub(crate) fn records(answer: &Value) -> Vec<&Value> {
    match answer["runs"].as_array() {
        Some(runs) => runs.iter().collect(),
        None => vec![answer],
    }
}

/// The record of each refit of a run, the one that predicts first, with its model in `store`.
pub(crate) fn refits<'a>(
    record: &'a Value,
    store: &'a RunStore,
) -> impl Iterator<Item = (&'a Value, &'a Model)> {
    let others = record["other_refits"].as_array().into_iter().flatten();
    let fitted = std::iter::once(record).chain(others);
    let fitted = fitted.filter(|one| !one["package"].is_null() || one[ARCHIVE].is_string());
    fitted.filter_map(|one| {
        if one[ARCHIVE].is_string() {
            return Some((one, store.models.first()?));
        }
        let outcome = &one["training_outcome"];
        let node = &outcome["outputs"][0]["binding"]["node_id"];
        let variant = &outcome["selected_variant_id"];
        let mut models = store.models.iter();
        let own = models.find(|model| *variant == *model.variant && *node == *model.node);
        Some((one, own?))
    })
}

/// `record` alone, without the other refits of its run.
pub(crate) fn alone(record: &Value) -> Value {
    let fields = record.as_object().into_iter().flatten();
    let fields = fields.filter(|(name, _)| *name != "other_refits");
    let fields = fields.map(|(name, value)| (name.clone(), value.clone()));
    Value::Object(fields.collect())
}

impl RunOutput {
    pub fn results(&self) -> Results {
        Results::of_call(self.stores.clone())
    }

    /// The record of the fitted model with this id, or of the one that `best` predicts with.
    pub fn model(&self, id: Option<&str>) -> Result<Value, String> {
        let runs = records(&self.record);
        let id = match (id, runs.as_slice()) {
            (None, [run]) => return fitted(run),
            (None, _) => effective(&self.results())?,
            (Some(id), _) => id.to_owned(),
        };
        let mut found = self.stores.iter().zip(&runs).filter_map(|(store, run)| {
            let model = store.models.iter().find(|model| model.id == id)?;
            Some((store, *run, model))
        });
        let (store, run, model) = found
            .next()
            .ok_or_else(|| format!("no model of this result has the id `{id}`"))?;
        let same = refits(run, store).find(|(_, own)| own.id == model.id);
        if let Some((record, _)) = same {
            return Ok(alone(record));
        }
        let others = refits(run, store).filter(|(_, own)| own.variant == model.variant);
        for (record, whole) in others {
            let Some(node) = node_inside(store, whole, model) else {
                return Ok(alone(record));
            };
            if let Ok(inner) = with_output(record, &node) {
                return Ok(alone(&inner));
            }
        }
        Err(not_refitted(&model.name))
    }
}

/// The node that answers for `model` in the fitted model `whole`. None for its own answer. A base
/// of a stack answers alone, and the model of a group with those of the other groups.
pub(crate) fn node_inside(store: &RunStore, whole: &Model, model: &Model) -> Option<String> {
    let at = |one: &Model| store.models.iter().position(|own| own.id == one.id);
    let mut answers = model;
    while answers.group.is_some() {
        let own = at(answers).map(|at| at as u32);
        let mut readers = store
            .models
            .iter()
            .filter(|one| one.variant == model.variant);
        let reader = readers.find(|one| own.is_some_and(|own| one.inputs.contains(&own)));
        answers = reader?;
    }
    (answers.id != whole.id).then(|| answers.node.clone())
}

/// The id of the model that `best` predicts with.
pub(crate) fn effective(results: &Results) -> Result<String, String> {
    let runs = results.stores.iter().filter(|run| !run.is_given());
    let chosen = match (&results.call, &runs.collect::<Vec<_>>()[..]) {
        (Some(call), _) => call.effective.clone(),
        (None, [store]) => {
            let chosen = match &store.selection {
                Some(own) => own.effective,
                // A run without a score has one model.
                None => (!store.models.is_empty()).then_some(0),
            };
            chosen.map(|at| store.models[at as usize].id.clone())
        }
        (None, []) if !results.stores.is_empty() => {
            return Err(another_program(&results.stores[0].run.name));
        }
        (None, _) => CallSelection::of(results)?.effective,
    };
    let none = "no run has a refitted model, so none can predict new samples. Run the recipe with \
                `refit: true`, or write `keep_models=\"all\"` in `run` to predict with the models of the folds";
    chosen.ok_or_else(|| none.into())
}

pub(crate) fn another_program(name: &str) -> String {
    format!(
        "`{name}` is the predictions of another program: these results have no fitted model for it"
    )
}

pub(crate) fn not_refitted(name: &str) -> String {
    format!(
        "`{name}` has no refit, so it cannot predict new samples. A run refits its best model, and \
         several with `\"refit\": {{\"top_k\": 3}}`."
    )
}

/// The name of the model that answers, a join or the base of a stack included.
pub(crate) fn model_name(model: &Value) -> String {
    let package = &model["package"];
    let node = package["output_bindings"][0]["node_id"].as_str();
    let graph = GraphSpec::deserialize(&package["template"]["graph"]).ok();
    let Some((graph, node)) = graph.zip(node) else {
        return String::new();
    };
    let own = graph.nodes.iter().filter(|one| one.id.as_str() == node);
    let mut models = models_of(&graph, own.map(|one| &one.id), &Value::Null).into_iter();
    models.next().map(|one| one.model.name).unwrap_or_default()
}

/// The record of a run, when it has a fitted model.
fn fitted(run: &Value) -> Result<Value, String> {
    if run.get("package").is_some_and(Value::is_null) {
        return Err(
            "this run has no refitted model, so it cannot predict new samples. Run the recipe with \
             `refit: true`, or write `keep_models=\"all\"` in `run` to predict with the models of the folds"
                .into(),
        );
    }
    Ok(alone(run))
}

/// The model that answers in the record `model`, when another model of its recipe is the last one.
pub(crate) fn inner_output(model: &Value) -> Option<&str> {
    let package = &model["package"];
    let inner = package["run_output_bindings"].as_array()?.first();
    inner.and(package["output_bindings"][0]["node_id"].as_str())
}

/// The record `model` with the answer of its model `node`, for new rows and in its file.
pub(crate) fn with_output(model: &Value, node: &str) -> Result<Value, String> {
    let package = crate::run_states::package(model)?;
    let node = NodeId::new(node).map_err(|error| error.to_string())?;
    let package = package.with_output(&node);
    let package = package.map_err(|error| error.to_string())?;
    let mut model = model.clone();
    model["package"] = without_states(|| serde_json::json!(package));
    Ok(model)
}

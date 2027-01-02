//! What a call of `run` gives: the fitted models, and the results of each recipe on each dataset.
use std::sync::Arc;

use dag_ml_core::NodeId;
use dag_ml_results::store::{Model, RunStore};
use serde_json::Value;

use crate::ask::{failure, refit, CallSelection, Results};
use crate::trained::{Fitted, Trained};

/// What one recipe gives on one dataset, beside its results.
#[derive(Clone, Debug, Default)]
pub struct TrainedRun {
    /// The refits of the run, the one that predicts first. A run without a refit has one item, which
    /// has no fitted model. A recipe without a model has no item.
    pub models: Vec<Trained>,
    /// The rows after the steps of a recipe without a model.
    pub rows: Option<Value>,
    /// The charts of the steps, for the caller only: a file keeps the results, not the spectra.
    pub charts: Vec<Value>,
}

/// The answer of a call of `run`. The languages hold it, or read the folder that
/// [`crate::run_folder`] writes of it.
#[derive(Clone, Debug, Default)]
pub struct RunOutput {
    pub runs: Vec<TrainedRun>,
    /// The results of each run, in the same order.
    pub stores: Vec<Arc<RunStore>>,
    /// The recipes that failed, with their place in the call and their message.
    pub failed: Vec<Value>,
    /// What the call says beside the warnings of its runs.
    pub warnings: Vec<String>,
}

/// The fitted models of a run, the one that predicts first, each with its line in `store`.
pub(crate) fn refits<'a>(
    run: &'a TrainedRun,
    store: &'a RunStore,
) -> impl Iterator<Item = (&'a Trained, &'a Model)> {
    run.models.iter().filter_map(|trained| {
        let own = match trained.fitted.as_ref()? {
            Fitted::File(_) => store.models.first(),
            Fitted::Package(_) => {
                let (variant, node) = trained.place()?;
                let mut models = store.models.iter();
                models.find(|own| own.variant == variant.as_str() && own.node == node.as_str())
            }
        };
        Some((trained, own?))
    })
}

impl RunOutput {
    pub fn results(&self) -> Results {
        Results {
            warnings: self.warnings.clone(),
            ..Results::of_call(self.stores.clone())
        }
    }

    /// The fitted model with this id, or the one that `best` predicts with.
    pub fn model(&self, id: Option<&str>) -> Result<Trained, String> {
        let has_models = self.runs.iter().any(|run| !run.models.is_empty());
        let id = match id {
            Some(id) => id.to_owned(),
            None if has_models => effective(&self.results())?,
            None => return Err("this recipe has no model, so it cannot predict new samples".into()),
        };
        let mut runs = self.stores.iter().zip(&self.runs);
        let found = runs.find_map(|(store, run)| {
            let model = store.models.iter().find(|model| model.id == id)?;
            Some((store, run, model))
        });
        let (store, run, model) =
            found.ok_or_else(|| format!("no model of this result has the id `{id}`"))?;
        if let Some((own, _)) = refits(run, store).find(|(_, own)| own.id == model.id) {
            return Ok(own.clone());
        }
        let others = refits(run, store).filter(|(_, own)| own.variant == model.variant);
        for (trained, whole) in others {
            let Some(node) = node_inside(store, whole, model) else {
                return Ok(trained.clone());
            };
            let node = NodeId::new(node).map_err(|error| error.to_string())?;
            if let Ok(inner) = trained.with_output(&node) {
                return Ok(inner);
            }
        }
        Err(not_refitted(store, model))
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
    let mut given = results.stores.iter().filter(|run| run.is_given());
    // A recipe that failed, or that has no model, has nothing to choose.
    let runs = results.stores.iter();
    let runs = runs.filter(|run| !run.is_given() && !run.models.is_empty());
    let chosen = match (&results.call, &runs.collect::<Vec<_>>()[..]) {
        (Some(call), _) => call.effective.clone(),
        (None, [store]) => {
            let chosen = match &store.selection {
                Some(own) => own.effective,
                // A run without a score has one model.
                None => Some(0),
            };
            chosen.map(|at| store.models[at as usize].id.clone())
        }
        (None, []) if !results.stores.is_empty() => match given.next() {
            Some(given) => return Err(another_program(&given.run.name)),
            None => None,
        },
        (None, _) => CallSelection::of(results)?.effective,
    };
    let none = "no run has a refitted model, so none can predict new samples. Run the recipe with \
                `refit: true`, or write `keep_models=\"all\"` in `run` to predict with the models of the folds";
    chosen.ok_or_else(|| {
        let stores = results.stores.iter();
        let mut failures = stores.flat_map(|store| {
            let models = store.models.iter();
            models.filter_map(|model| failed_refit(store, model))
        });
        failures.next().unwrap_or_else(|| none.into())
    })
}

/// Why the refit of this model gave nothing, when it failed.
fn failed_refit(store: &RunStore, model: &Model) -> Option<String> {
    let at = store.models.iter().position(|own| own.id == model.id)?;
    let error = failure(&refit(store, at as u32)?.state)?;
    Some(format!(
        "`{}` cannot predict new samples: its refit on all the training rows failed: {error}. Its \
         cross-validation is kept",
        model.name
    ))
}

pub(crate) fn another_program(name: &str) -> String {
    format!(
        "`{name}` is the predictions of another program: these results have no fitted model for it"
    )
}

pub(crate) fn not_refitted(store: &RunStore, model: &Model) -> String {
    failed_refit(store, model).unwrap_or_else(|| {
        format!(
            "`{}` has no refit, so it cannot predict new samples. A run refits its best model, and \
             several with `\"refit\": {{\"top_k\": 3}}`.",
            model.name
        )
    })
}

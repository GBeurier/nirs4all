//! One fit for two models. With one holdout fold whose training rows are those of the final
//! model, the model of the fold is the final model, unless its fit reads anything else: a seed of
//! its own, other parameters, or rows that a step before it changed.
use super::*;
use dag_ml_core::{
    FoldId, FoldSet, NodeId, RefitScope, TrainingContractProjection, TrainingRequest,
};

/// The fold and the nodes of [`FeatureStore::fold_models`], in the diagnostics of an outcome.
pub(crate) const FINAL_MODEL_OF_FOLD: &str = "final_model_of_fold";

pub(super) struct OnlyFold {
    fold: FoldId,
    /// The fitted state of each model, with what its fit read.
    fitted: Mutex<BTreeMap<NodeId, (Read, StateBytes)>>,
    /// The models that have no second fit.
    reused: Mutex<BTreeSet<NodeId>>,
}

/// What a fit reads: its parameters and its rows.
struct Read {
    params: NodeParams,
    folds: Option<FoldSet>,
    rows: NumericView,
}

impl Read {
    /// Whether the fit of `task` on `rows` reads the same, bit by bit.
    fn is(&self, task: &NodeTask, rows: &NumericView) -> bool {
        let same = |one: &NumericMatrix, other: &NumericMatrix| {
            let mut cells = one.values.iter().zip(&other.values);
            (one.rows, one.cols) == (other.rows, other.cols)
                && cells.all(|(one, other)| one.to_bits() == other.to_bits())
        };
        let own = &self.rows;
        let targets = match (&own.y, &rows.y) {
            (Some(one), Some(other)) => same(one, other),
            (one, other) => one.is_none() && other.is_none(),
        };
        self.params == task.node_plan.params
            && self.folds == task.inner_fold_set
            && own.sample_ids == rows.sample_ids
            && own.target_names == rows.target_names
            && own.y_validity_masks == rows.y_validity_masks
            && targets
            && same(&own.x, &rows.x)
    }
}

impl SharedState {
    /// Keep the fitted model of the only fold for the final model.
    pub(super) fn keep_fold_model(
        &self,
        task: &NodeTask,
        method: &NodeMethod,
        rows: &NumericView,
        export: impl FnOnce() -> Result<StateBytes>,
    ) -> Result<()> {
        let only = self.only_fold.get();
        let Some(only) = only.filter(|only| task.fold_id.as_ref() == Some(&only.fold)) else {
            return Ok(());
        };
        let host = method.host.as_ref();
        let declared = &method.declared;
        // The final fit has another seed, and other recorded draws. A second domain is no row
        // of this fit.
        if host.is_some_and(|host| host.used_seed().is_some())
            || declared.draws.is_some()
            || declared.target_domain.is_some()
            || task.warm_start_fold.is_some()
        {
            return Ok(());
        }
        // The final fit says why a model cannot be stored.
        if let Ok(state) = export() {
            let fitted = only.fitted.lock();
            let mut fitted = fitted.map_err(|_| lock_poisoned("model of the fold"))?;
            let read = Read {
                params: task.node_plan.params.clone(),
                folds: task.inner_fold_set.clone(),
                rows: rows.clone(),
            };
            fitted.insert(task.node_plan.node_id.clone(), (read, state));
        }
        Ok(())
    }

    /// The model of the only fold, when the final fit of this task reads the same.
    pub(super) fn fold_model(
        &self,
        task: &NodeTask,
        rows: &NumericView,
    ) -> Result<Option<StateBytes>> {
        let Some(only) = self.only_fold.get() else {
            return Ok(None);
        };
        let node = &task.node_plan.node_id;
        let fitted = only.fitted.lock();
        let mut fitted = fitted.map_err(|_| lock_poisoned("model of the fold"))?;
        let Some((of_fold, state)) = fitted.remove(node) else {
            return Ok(None);
        };
        if !of_fold.is(task, rows) {
            return Ok(None);
        }
        let reused = only.reused.lock();
        let mut reused = reused.map_err(|_| lock_poisoned("model of the fold"))?;
        reused.insert(node.clone());
        Ok(Some(state))
    }
}

impl FeatureStore {
    /// Let the final models be those of the fold, in a run of one pipeline and one fold.
    pub(crate) fn fit_once(
        &self,
        request: &TrainingRequest,
        projection: &TrainingContractProjection,
    ) {
        let split = projection.plan.campaign.split_invocation.as_ref();
        let split = split.filter(|split| split.refit_scope == RefitScope::HoldoutTrain);
        let folds = split.and_then(|split| split.fold_set.as_ref());
        let one = request.options.refit && projection.plan.variants.len() < 2;
        if let Some([fold]) = folds.filter(|_| one).map(|folds| folds.folds.as_slice()) {
            let only = OnlyFold {
                fold: fold.fold_id.clone(),
                fitted: Mutex::default(),
                reused: Mutex::default(),
            };
            assert!(self.0.only_fold.set(only).is_ok(), "a new feature store");
        }
    }

    /// The fold and the nodes whose final model is that of the fold.
    pub(crate) fn fold_models(&self) -> Result<Option<serde_json::Value>> {
        let Some(only) = self.0.only_fold.get() else {
            return Ok(None);
        };
        let reused = only.reused.lock();
        let reused = reused.map_err(|_| lock_poisoned("model of the fold"))?;
        let models = serde_json::json!({"fold_id": only.fold, "nodes": *reused});
        Ok((!reused.is_empty()).then_some(models))
    }
}

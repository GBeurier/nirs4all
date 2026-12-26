//! The final model of a stack. DAG-ML gives it the predictions of the branch models:
//! for a training row those of models that did not see the row, and apart from them the
//! ones of the held-out rows. They replace the features that the model reads, or follow them
//! in a stack that keeps features, so every Methods model can end a stack. With steps after
//! the merge, the same table is the input of these steps.

use super::*;
use dag_ml_core::runtime::StackingDelivery;
use dag_ml_core::SampleId;

impl SharedState {
    /// The predictions of the branch models at the rows of `dataset`, for the final model
    /// of a stack; the other models read `dataset`.
    pub(super) fn stacked(
        &self,
        task: &NodeTask,
        dataset: Arc<FeatureSet>,
    ) -> Result<Arc<FeatureSet>> {
        use StackingDelivery::{Oof, Outer, Predict, Refit, Test};
        if task.stacking_features.is_empty() {
            return Ok(dataset);
        }
        let (fit, test) = match task.phase {
            Phase::FitCv => (Oof, Test),
            Phase::Refit => (Oof, Refit),
            _ => (Predict, Test),
        };
        let views = [
            (fit, Some(&dataset.fit)),
            (Outer, dataset.validation.as_ref()),
            (test, dataset.test.as_ref()),
        ];
        let read = views.iter().filter(|(_, rows)| rows.is_some());
        let read = read.map(|(delivery, _)| delivery).collect::<BTreeSet<_>>();
        if !read.into_iter().eq(task.stacking_features.keys())
            || (task.phase == Phase::FitCv && dataset.validation.is_none())
        {
            return Err(invalid(
                task,
                "has other rows than the predictions that it reads",
            ));
        }
        // At its port `x`, the features that DAG-ML gives beside the predictions.
        let keeps_features = crate::methods::residual::feature_port(task) == "x";
        let table = |view: (_, Option<&NumericView>)| {
            let predicted = table(task, view)?;
            Ok::<_, DagMlError>(match view.1 {
                Some(rows) if keeps_features => predicted.map(|table| beside(rows, table)),
                _ => predicted,
            })
        };
        let [Some(mut fit), validation, test] =
            [table(views[0])?, table(views[1])?, table(views[2])?]
        else {
            return Err(invalid(task, "has no rows"));
        };
        // A row that `exclude` removed in this fit trains no model of the stack.
        let store = self.features.lock();
        let store = store.map_err(|_| lock_poisoned("feature store"))?;
        let scope = store.get(&FeatureScope::from_task(task));
        let removed = scope.iter().flat_map(|scope| &scope.removed);
        let removed =
            removed.filter(|((phase, fold, _), _)| (phase, fold) == (&task.phase, &task.fold_id));
        let removed = removed.flat_map(|(_, rows)| rows).collect::<BTreeSet<_>>();
        let keep = fit.sample_ids.iter().map(|id| !removed.contains(id));
        fit = keep_rows(&fit, &keep.collect::<Vec<_>>());
        drop(store);
        Ok(Arc::new(FeatureSet {
            layout: dataset.layout.host_output(false)?,
            fit,
            validation,
            test,
            fit_scoring: None,
            mixed_targets: false,
            rows: RowUse::Every,
        }))
    }
}

/// The controller of the joins of predictions. The table of a stack is the features of the
/// next steps; DAG-ML computes every other join itself.
pub(super) struct PredictionJoin {
    id: ControllerId,
    shared: Arc<SharedState>,
}

impl PredictionJoin {
    pub(super) fn new(shared: Arc<SharedState>) -> Result<Self> {
        let id = ControllerId::new(crate::methods::METHODS_RESIDUAL_FUSION_CONTROLLER)?;
        Ok(Self { id, shared })
    }
}

impl RuntimeController for PredictionJoin {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn retain_run_resources(
        &self,
        run_id: &RunId,
        variant_id: Option<&VariantId>,
    ) -> Result<Option<Arc<dyn std::fmt::Debug + Send + Sync>>> {
        retain_feature_store(&self.shared, run_id, variant_id)
    }

    fn invoke_with_data_provider(
        &self,
        task: &NodeTask,
        provider: &dyn RuntimeDataProvider,
    ) -> Result<NodeResult> {
        if task.stacking_features.is_empty() {
            return self.invoke(task);
        }
        let rows = self.shared.input_features(
            task,
            provider,
            crate::methods::residual::feature_port(task),
            false,
        )?;
        let table = self.shared.stacked(task, rows)?;
        self.shared.emit_table(task, &self.id, table)
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let node = &task.node_plan.node_id;
        Err(DagMlError::RuntimeValidation(format!(
            "`{node}` joins predictions in a way that DAG-ML does not compute"
        )))
    }
}

/// A fit that reads the predictions of other models learns their residuals or ends a stack.
/// Without the deliveries of a stack, nothing tells which rows the predictions come from.
pub(super) fn refuse_undelivered(task: &NodeTask) -> Result<()> {
    if matches!(task.phase, Phase::FitCv | Phase::Refit)
        && !task.prediction_inputs.is_empty()
        && task.residual_targets.is_none()
        && task.stacking_features.is_empty()
    {
        return Err(invalid(task, "has no separate held-out predictions"));
    }
    Ok(())
}

/// The predictions of one delivery, one column for each branch model in the order of the
/// task, and one more for a model whose source lacks samples: 1 for those that it has. The names
/// of the rows join them to the targets, never their positions.
fn table(
    task: &NodeTask,
    (delivery, rows): (StackingDelivery, Option<&NumericView>),
) -> Result<Option<NumericView>> {
    let Some(rows) = rows else {
        return Ok(None);
    };
    let sources = task.stacking_features[&delivery].iter().map(|source| {
        let input = task.prediction_inputs.get(&source.key);
        input.map(|input| (source, input))
    });
    let sources = sources.collect::<Option<Vec<_>>>();
    let sources = sources.filter(|sources| !sources.is_empty());
    let sources = sources.ok_or_else(|| invalid(task, "lacks predictions of a branch model"))?;
    let first = sources[0].1.sample_ids.iter().enumerate();
    let first = first
        .map(|(row, id)| (id, row))
        .collect::<BTreeMap<&SampleId, _>>();
    let row_values = |id: &SampleId| {
        let first = *first.get(id)?;
        let mut values = Vec::with_capacity(sources.len());
        for (source, input) in &sources {
            let row = source.row_indices.get(first).copied().unwrap_or(first);
            let predicted = input.values.get(row)?;
            if input.sample_ids.get(row)? != id {
                return None;
            }
            match source.column {
                Some(column) => values.push(*predicted.get(column)?),
                None => values.extend(predicted),
            }
            // The predictions of a sample without the source of the model are 0.
            if let Some(presence) = &input.source_presence {
                values.push(f64::from(*presence.get(row)?));
            }
        }
        Some(values)
    };
    let values = rows.sample_ids.iter().map(row_values);
    let values = values.collect::<Option<Vec<_>>>();
    let values = values.filter(|values| values.len() == first.len());
    let values = values.ok_or_else(|| {
        let detail = "reads predictions of other rows than those of the dataset";
        invalid(task, detail)
    })?;
    let x = NumericMatrix {
        rows: values.len(),
        cols: values.first().map_or(0, Vec::len),
        values: values.concat(),
    };
    x.validate("predictions of the branch models")?;
    Ok(Some(with_features(rows, x)))
}

/// The features of `rows`, then the columns of `table`, which has the same rows.
fn beside(rows: &NumericView, table: NumericView) -> NumericView {
    let (features, predicted) = (&rows.x, &table.x);
    let row = |matrix: &NumericMatrix, row: usize| {
        matrix.values[row * matrix.cols..(row + 1) * matrix.cols].to_vec()
    };
    let values = (0..features.rows).flat_map(|at| [row(features, at), row(predicted, at)].concat());
    let x = NumericMatrix {
        values: values.collect(),
        rows: features.rows,
        cols: features.cols + predicted.cols,
    };
    with_features(&table, x)
}

fn invalid(task: &NodeTask, detail: &str) -> DagMlError {
    let node = &task.node_plan.node_id;
    DagMlError::RuntimeValidation(format!("the final model `{node}` of a stack {detail}"))
}

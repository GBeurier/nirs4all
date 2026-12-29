//! What the charts of a recipe show: the rows that a step gives in the final fit, the rows
//! that a filter removes and the copies that an augmentation adds. A step of the final fit
//! only notes them. Nothing reads them before the run is complete. The steps of a stored model
//! note the new rows of a prediction in the same way, and a model the rows that it reads.
use super::*;
use serde_json::{json, Value};

type OfVariant<T> = BTreeMap<(Option<VariantId>, dag_ml_core::NodeId), T>;

/// The steps to show, and what the final fits gave for them.
pub(crate) struct ShownSteps {
    nodes: BTreeSet<dag_ml_core::NodeId>,
    /// The targets of the rows of the dataset, for a chart after a step on them. No fit reads them.
    targets: Option<NumericMatrix>,
    /// The columns of a stored model, for the rows of a prediction. The final fit of a run has
    /// them in its data.
    columns: Option<ReadColumns>,
    notes: Mutex<Notes>,
}

thread_local! {
    /// The steps that the prediction of this thread shows.
    static ASKED: RefCell<Option<Arc<ShownSteps>>> = const { RefCell::new(None) };
}

#[derive(Default)]
pub(super) struct Notes {
    given: OfVariant<Arc<FeatureSet>>,
    removed: OfVariant<StepRows>,
    copies: BTreeMap<String, StepCopy>,
    shapes: OfVariant<[usize; 2]>,
    /// The first target of the rows of the dataset after each step on the target.
    targets: BTreeMap<Option<VariantId>, Vec<Vec<f64>>>,
    pub(super) widths: Vec<ModelWidth>,
    choices: OfVariant<Value>,
}

/// The columns of the matrix that a model read in one fit.
#[derive(Clone, Deserialize, Serialize)]
pub(crate) struct ModelWidth {
    pub variant: Option<VariantId>,
    pub node: dag_ml_core::NodeId,
    /// `None` for the final model.
    pub fold: Option<dag_ml_core::FoldId>,
    pub columns: usize,
}

/// The original of a copy and the operator that made it.
#[derive(Clone, Debug)]
pub(crate) struct StepCopy {
    pub origin: String,
    pub operator: String,
}

/// Rows of a step, with the sources that its columns come from.
#[derive(Clone)]
pub(crate) struct StepRows {
    pub sources: Vec<crate::methods::SourceColumns>,
    pub columns: usize,
    /// The names of the columns of a stored model that are still there.
    pub names: Option<Vec<Option<String>>>,
    pub ids: Vec<String>,
    /// The number of training rows, which come first. The others are test rows.
    pub trained: usize,
    pub x: Vec<f64>,
    /// The first target of the training rows, when an augmentation mixed it.
    pub mixed: Option<Vec<f64>>,
}

impl StepRows {
    fn of(layout: &Layout, fit: &NumericView, test: Option<&NumericView>) -> Self {
        let mut sources = layout.sources.clone();
        let axis = layout.source_axis().filter(|axis| !axis.0.is_empty());
        match sources.as_mut_slice() {
            [] => sources.push(crate::methods::SourceColumns {
                name: String::new(),
                columns: fit.x.cols,
                axis,
                presence: false,
                form: None,
            }),
            [only] => (only.axis, only.columns) = (axis, fit.x.cols),
            _ => {}
        }
        let rows = [Some(fit), test].into_iter().flatten();
        let ids = rows.clone().flat_map(|rows| &rows.sample_ids);
        Self {
            sources,
            columns: fit.x.cols,
            names: None,
            ids: ids.map(ToString::to_string).collect(),
            trained: fit.sample_ids.len(),
            x: rows.flat_map(|rows| &rows.x.values).copied().collect(),
            mixed: None,
        }
    }
}

impl ShownSteps {
    pub(crate) fn of(nodes: BTreeSet<dag_ml_core::NodeId>, targets: Option<NumericMatrix>) -> Self {
        Self {
            nodes,
            targets,
            columns: None,
            notes: Mutex::default(),
        }
    }

    /// Let the prediction that `predict` makes note the rows of `nodes`. `columns` are those of
    /// the model.
    pub(crate) fn in_prediction<T>(
        nodes: BTreeSet<dag_ml_core::NodeId>,
        columns: ReadColumns,
        predict: impl FnOnce() -> T,
    ) -> (T, Arc<Self>) {
        struct Restore(Option<Arc<ShownSteps>>);
        impl Drop for Restore {
            fn drop(&mut self) {
                ASKED.set(self.0.take());
            }
        }
        let shown = Arc::new(Self {
            columns: Some(columns),
            ..Self::of(nodes, None)
        });
        let _before = Restore(ASKED.replace(Some(Arc::clone(&shown))));
        (predict(), shown)
    }

    /// The steps that the prediction of this thread shows, for its feature store.
    pub(super) fn asked() -> OnceLock<Arc<Self>> {
        ASKED.with_borrow(|asked| asked.clone().map_or_else(OnceLock::new, OnceLock::from))
    }

    pub(super) fn with_columns(
        &self,
        data: Arc<MethodsDatasetOperands>,
        width: usize,
    ) -> Arc<MethodsDatasetOperands> {
        match &self.columns {
            Some(columns) => columns.given_to(data, width),
            None => data,
        }
    }

    /// The rows after `node` in a prediction: those that it gives, or those that a model reads.
    /// `of_source` says that its columns come from the sources of the model only.
    pub(crate) fn predicted(
        &self,
        node: &dag_ml_core::NodeId,
        of_source: bool,
    ) -> Option<StepRows> {
        let notes = self.notes();
        let mut given = notes.given.iter();
        let (_, given) = given.find(|((_, other), _)| other == node)?;
        let mut rows = StepRows::of(&given.layout, &given.fit, None);
        let columns = self.columns.as_ref()?;
        rows.names = columns.names(&given.layout);
        if let [only] = rows.sources.as_mut_slice() {
            let unnamed = only.name.is_empty() && of_source;
            if let (true, Some(name)) = (unnamed, &columns.source) {
                only.name.clone_from(name);
            }
        }
        Some(rows)
    }

    pub(super) fn notes(&self) -> std::sync::MutexGuard<'_, Notes> {
        self.notes.lock().unwrap_or_else(|error| error.into_inner())
    }

    /// The rows after `node` in the final fit of `variant`.
    pub(crate) fn rows(
        &self,
        variant: Option<&VariantId>,
        node: &dag_ml_core::NodeId,
    ) -> Option<StepRows> {
        let notes = self.notes();
        let given = notes.given.get(&(variant.cloned(), node.clone()))?;
        let mut rows = StepRows::of(&given.layout, &given.fit, given.test.as_ref());
        let y = given.fit.y.as_ref().filter(|_| given.mixed_targets);
        rows.mixed = y.map(|y| y.values.chunks(y.cols).map(|row| row[0]).collect());
        Some(rows)
    }

    /// The first target of the rows of the dataset after the first `steps` steps on it, as the
    /// final fit of `variant` learned them.
    pub(crate) fn targets(&self, variant: Option<&VariantId>, steps: usize) -> Option<Vec<f64>> {
        let notes = self.notes();
        let after = notes.targets.get(&variant.cloned())?;
        after.get(steps.checked_sub(1)?).cloned()
    }

    /// The training rows that the filter `node` removed, as the filter read them.
    pub(crate) fn removed(
        &self,
        variant: Option<&VariantId>,
        node: &dag_ml_core::NodeId,
    ) -> Option<StepRows> {
        let notes = self.notes();
        notes
            .removed
            .get(&(variant.cloned(), node.clone()))
            .cloned()
    }

    /// The copies of the training rows, by their names.
    pub(crate) fn copies(&self) -> BTreeMap<String, StepCopy> {
        self.notes().copies.clone()
    }

    /// The columns that each model read in each of its fits.
    pub(crate) fn widths(&self) -> Vec<ModelWidth> {
        self.notes().widths.clone()
    }

    /// Associate a step with the refit that actually kept it.
    pub(crate) fn choices(&self, outcome: &dag_ml_core::TrainingOutcome) -> Vec<Value> {
        let notes = self.notes();
        if notes.choices.is_empty() {
            return Vec::new();
        }
        let variant = &outcome.selected_variant_id;
        let states = outcome.execution_bundle.refit_artifacts.iter();
        let steps = states.filter(|state| {
            state.fold_id.is_none() && target_state_index(&state.artifact).is_none()
        });
        let rows = steps.filter_map(|state| {
            let node = &state.node_id;
            let entries = [Some(variant.clone()), None]
                .into_iter()
                .find_map(|id| notes.choices.get(&(id, node.clone())))?;
            let method = fitted_method_id(&state.artifact);
            Some(json!({
                "run_id": outcome.run_id, "variant_id": variant, "node_id": node,
                "method_id": method, "entries": entries
            }))
        });
        rows.collect()
    }

    /// The training rows and the columns that each node gave.
    pub(crate) fn shapes(
        &self,
        variant: Option<&VariantId>,
    ) -> BTreeMap<dag_ml_core::NodeId, [usize; 2]> {
        let notes = self.notes();
        let own = notes
            .shapes
            .iter()
            .filter(|((of, _), _)| of.as_ref() == variant);
        own.map(|((_, node), shape)| (node.clone(), *shape))
            .collect()
    }
}

impl SharedState {
    fn shown(&self, task: &NodeTask) -> Option<&ShownSteps> {
        let shown = self.shown.get().filter(|shown| match shown.columns {
            Some(_) => task.phase == Phase::Predict,
            None => task.phase == Phase::Refit,
        });
        shown.map(Arc::as_ref)
    }

    pub(super) fn note_choices(
        &self,
        task: &NodeTask,
        method: &NativeMethod,
        fitted: &Fitted,
    ) -> Result<()> {
        let (Some(shown), Fitted::Native(estimator)) = (self.shown.get(), fitted) else {
            return Ok(());
        };
        let selector = method.roles.contains(&N4mRole::Selector);
        // In the 2.32 manifest a fit can choose bands, blocks, an operator
        // or a parameter by cross-validation. Leave other fit results untouched.
        if !selector
            && !method.uses("blocks")
            && !method
                .params
                .iter()
                .any(|p| matches!(p.name.as_str(), "cv" | "op_kinds"))
        {
            return Ok(());
        }
        if let Some(entries) =
            choices(estimator, selector).map_err(|e| native_error("fit_result", e))?
        {
            let key = (task.variant_id.clone(), task.node_plan.node_id.clone());
            shown.notes().choices.insert(key, entries);
        }
        Ok(())
    }

    /// Note the rows that a model reads in a prediction.
    pub(super) fn note_input(&self, task: &NodeTask, features: &Arc<FeatureSet>) {
        if task.phase == Phase::Predict {
            self.note_output(task, features);
        }
    }

    /// Note the columns that a model reads to learn.
    pub(super) fn note_width(&self, task: &NodeTask, features: &FeatureSet) {
        if matches!(task.phase, Phase::FitCv | Phase::Refit) {
            let note = RunNote::Width(ModelWidth {
                variant: task.variant_id.clone(),
                node: task.node_plan.node_id.clone(),
                fold: task.fold_id.clone(),
                columns: features.fit.x.cols,
            });
            note.add();
        }
    }

    /// Note the targets of the dataset after each step that the final model fitted on its own.
    pub(super) fn note_targets(
        &self,
        task: &NodeTask,
        context: &Context,
        index: Option<usize>,
        steps: &[Fitted],
    ) -> Result<()> {
        let shown = self.shown(task).filter(|_| index.unwrap_or(0) == 0);
        let Some((shown, y)) = shown.and_then(|shown| Some((shown, shown.targets.as_ref()?)))
        else {
            return Ok(());
        };
        let cols = index.map_or(y.cols, |_| 1);
        let rows = y.values.chunks(y.cols).map(|row| &row[..cols]);
        let known = rows.map(|row| row.iter().all(|cell| cell.is_finite()).then_some(row));
        let known = known.collect::<Vec<_>>();
        let mut values = NumericMatrix {
            values: known.iter().flatten().copied().flatten().copied().collect(),
            rows: known.iter().flatten().count(),
            cols,
        };
        let mut after = Vec::new();
        for step in steps {
            values = step.transform(context, &values, &[])?;
            let mut made = values.values.chunks(values.cols).map(|row| row[0]);
            let first = |row: &Option<&[f64]>| row.and_then(|_| made.next()).unwrap_or(f64::NAN);
            after.push(known.iter().map(first).collect());
        }
        let variant = task.variant_id.clone();
        shown.notes().targets.entry(variant).or_insert(after);
        Ok(())
    }

    /// Note the output of a step of the final fit.
    pub(super) fn note_output(&self, task: &NodeTask, features: &Arc<FeatureSet>) {
        if let Some(shown) = self.shown(task) {
            let node = task.node_plan.node_id.clone();
            let shape = [features.fit.sample_ids.len(), features.fit.x.cols];
            let is_shown = shown.nodes.contains(&node);
            let key = (task.variant_id.clone(), node);
            let mut notes = shown.notes();
            if is_shown {
                notes.given.insert(key.clone(), Arc::clone(features));
            }
            notes.shapes.insert(key, shape);
        }
    }

    /// Note the training rows that a filter removes, when a chart after it is asked for.
    pub(super) fn note_removed(&self, task: &NodeTask, features: &FeatureSet, keep: &[bool]) {
        let shown = self.shown(task).filter(|shown| !shown.nodes.is_empty());
        if let Some(shown) = shown {
            let removed = keep.iter().map(|keep| !keep).collect::<Vec<_>>();
            let rows = keep_rows(&features.fit, &removed);
            let rows = StepRows::of(&features.layout, &rows, None);
            let key = (task.variant_id.clone(), task.node_plan.node_id.clone());
            shown.notes().removed.insert(key, rows);
        }
    }

    /// Note the original and the operator of each copy.
    pub(super) fn note_copies<'a>(
        &self,
        task: &NodeTask,
        copies: impl Iterator<Item = (&'a SampleId, &'a SampleId, &'a str)>,
    ) {
        let shown = self.shown(task).filter(|shown| !shown.nodes.is_empty());
        if let Some(shown) = shown {
            let copies = copies.map(|(copy, origin, operator)| {
                let (origin, operator) = (origin.to_string(), operator.to_owned());
                (copy.to_string(), StepCopy { origin, operator })
            });
            shown.notes().copies.extend(copies);
        }
    }
}

/// ABI 2.32 has no output tags. For methods that select, keep the decision,
/// descriptions of the candidates and their criteria. A bare "scores" is a
/// band ranking only on a selector. A chromosome is a mask per run and band.
fn choice_entry(name: &str, selector: bool) -> bool {
    if selector {
        let rank = name.ends_with("_rank") || name.ends_with("_frequencies");
        let criterion = name.ends_with("threshold")
            || name.contains("rmse")
            || name.starts_with("press")
            || name.starts_with("components_by_");
        if rank
            || criterion
            || matches!(
                name,
                "scores"
                    | "method"
                    | "intervals"
                    | "candidate_interval_indices"
                    | "components_path"
                    | "metrics_matrix"
                    | "cv_press"
                    | "variable_importance"
                    | "variable_order"
                    | "probability"
                    | "importance"
                    | "p_values"
                    | "selection_frequency"
                    | "mean_error_increase"
                    | "test_error_by_iteration"
                    | "n_components_selected"
                    | "relevance"
                    | "threshold_mode"
                    | "frequency_cut"
                    | "reliability_index"
            )
        {
            return true;
        }
    }
    name.starts_with("selected_")
        || (name.starts_with("best_") && name != "best_chromosome_by_run")
        || name.ends_with("_scores")
        || name.ends_with("_names")
        || matches!(
            name,
            "operator_kinds"
                | "operator_param_offsets"
                | "operator_params"
                | "chain_offsets"
                | "chain_params"
                | "op_kinds"
                | "param_offsets"
                | "branches"
                | "candidate_routes"
                | "screened_chain_ids"
                | "rmse_curves"
                | "mean_fold_rmse"
                | "blend_oof_rmse"
                | "candidate_rmse"
                | "fold_standard_error"
                | "aom_pls_score_mode"
                | "criterion"
                | "gap_penalty"
                | "std_penalty"
        )
}

fn choices(
    estimator: &Estimator,
    selector: bool,
) -> std::result::Result<Option<Value>, n4m::Error> {
    let Some(result) = estimator.fit_result()? else {
        return Ok(None);
    };
    #[cfg(target_arch = "wasm32")]
    let entries = result.fit_entries(|name| choice_entry(name, selector))?;
    #[cfg(not(target_arch = "wasm32"))]
    let entries = {
        use dag_ml_core::ProcedureF64;
        use roles::ResultEntryKind::*;
        let mut entries = serde_json::Map::new();
        for entry in result.entries()? {
            let name = entry.name.as_str();
            if !choice_entry(name, selector) {
                continue;
            }
            let value = match entry.kind {
                Scalar => json!(ProcedureF64(result.scalar(name)?)),
                StringVector => json!(result.string_vector(name)?),
                IntVector => json!(result.int_vector(name)?),
                Int64Vector => json!(result.int64_vector(name)?),
                DoubleMatrix => {
                    let m = result.double_matrix(name)?;
                    (0..m.rows)
                        .map(|i| {
                            let row = &m.data[i * m.cols..(i + 1) * m.cols];
                            row.iter()
                                .map(|&x| json!(ProcedureF64(x)))
                                .collect::<Value>()
                        })
                        .collect()
                }
            };
            entries.insert(entry.name, value);
        }
        entries
    };
    Ok((!entries.is_empty()).then_some(Value::Object(entries)))
}

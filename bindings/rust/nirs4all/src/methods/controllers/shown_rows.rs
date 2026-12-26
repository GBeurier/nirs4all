//! What the charts of a recipe show: the rows that a step gives in the final fit, the rows
//! that a filter removes and the copies that an augmentation adds. A step of the final fit
//! only notes them. Nothing reads them before the run is complete.
use super::*;

type OfVariant<T> = BTreeMap<(Option<VariantId>, dag_ml_core::NodeId), T>;

/// The steps to show, and what the final fits gave for them.
#[derive(Default)]
#[cfg_attr(target_arch = "wasm32", allow(dead_code))] // The browser draws no chart step.
pub(crate) struct ShownSteps {
    nodes: BTreeSet<dag_ml_core::NodeId>,
    notes: Mutex<Notes>,
}

#[derive(Default)]
pub(super) struct Notes {
    given: OfVariant<Arc<FeatureSet>>,
    removed: OfVariant<StepRows>,
    copies: BTreeMap<String, StepCopy>,
    shapes: OfVariant<[usize; 2]>,
    pub(super) widths: Vec<ModelWidth>,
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
            ids: ids.map(ToString::to_string).collect(),
            trained: fit.sample_ids.len(),
            x: rows.flat_map(|rows| &rows.x.values).copied().collect(),
            mixed: None,
        }
    }
}

impl ShownSteps {
    pub(crate) fn of(nodes: BTreeSet<dag_ml_core::NodeId>) -> Self {
        Self {
            nodes,
            ..Self::default()
        }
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
        let shown = self.shown.get().filter(|_| task.phase == Phase::Refit);
        shown.map(Arc::as_ref)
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

//! Branches by filter, by tag and by metadata. DAG-ML lowers the first two to one
//! `tag` node, one chain of transforms for each mark and one feature join.
//!
//! The filter fits on the training rows of the fit and marks every row from X
//! alone. The marks stay with the output handle of the tag node, so they belong
//! to one variant, one fold and one phase. The first node of a chain takes the
//! rows of its mark, and the join puts the rows back in the order of the tag node.
//!
//! A branch by metadata has no tag node: the label of a row is its value in one
//! column of the relations. DAG-ML gives one chain to each value of the training
//! rows, and [`FeatureStore::bind_rows`] refuses a row without a chain.

use super::*;
use dag_ml_core::{
    BranchViewPlan, CellText, GraphSpec, NodeId, SampleId, SampleRelation, SampleRelationSet,
    ROW_MARK_FLAGGED, ROW_MARK_KEPT,
};
use dag_ml_data_crate::Codes;
use std::collections::HashMap;

/// The text of each row, by metadata column.
pub(super) type RowLabels = BTreeMap<String, RowTexts>;

/// One text for each row, or none for a row without a value.
pub(super) struct RowTexts {
    places: HashMap<SampleId, u32>,
    texts: Codes,
}

impl RowTexts {
    /// The cells of one metadata column.
    fn of<'a>(column: &str, records: impl Iterator<Item = &'a SampleRelation> + Clone) -> Self {
        let text = |row: &SampleRelation| row.metadata.get(column).and_then(CellText::cell_text);
        let names = records.clone().map(|row| row.sample_id.clone());
        Self {
            places: names.zip(0..).collect(),
            texts: Codes::of(records.map(text)),
        }
    }

    pub(super) fn text(&self, id: &SampleId) -> Option<&str> {
        self.texts.text(*self.places.get(id)? as usize)
    }
}

/// What a feature set is in a branch that separates the rows.
#[derive(Clone)]
pub(super) enum RowUse {
    /// All the rows of the task, without marks.
    Every,
    /// Output of a tag node: true for each row that the filter keeps.
    Marked(BTreeMap<SampleId, bool>),
    /// The rows of one chain of the branch.
    Part(Part),
    /// The rows that the source of a model has, with the input of the model.
    OfSource(Arc<FeatureSet>),
}

#[derive(Clone)]
pub(super) struct Part {
    /// Input of the branch: every row, with its mark after a tag node.
    whole: Arc<FeatureSet>,
    key: RowKey,
    /// No training row comes here: `fit` holds all of them, and none
    /// goes to the join.
    borrowed: bool,
}

impl RowUse {
    /// The input of the branch, when this set holds some of its rows.
    pub(super) fn whole(&self) -> Option<&Arc<FeatureSet>> {
        match self {
            Self::Part(part) => Some(&part.whole),
            Self::OfSource(whole) => Some(whole),
            _ => None,
        }
    }

    /// The rows of `whole` that a source has.
    pub(super) fn of_source(&self, whole: &Arc<FeatureSet>) -> Self {
        match self {
            Self::Part(part) => Self::Part(part.clone()),
            _ => Self::OfSource(Arc::clone(whole)),
        }
    }

    /// Whether these are the rows of a chain that has no training row.
    pub(super) fn is_borrowed(&self) -> bool {
        matches!(self, Self::Part(part) if part.borrowed)
    }

    /// The rows after a filter. Those that it removed from a chain leave the input of the
    /// branch too, which the steps on the target learn from.
    pub(super) fn without(&self, removed: &BTreeSet<&SampleId>) -> Self {
        let Self::Part(part) = self else {
            return Self::Every;
        };
        let keep = |rows: &NumericView| {
            let ids = rows.sample_ids.iter();
            keep_rows(
                rows,
                &ids.map(|id| !removed.contains(id)).collect::<Vec<_>>(),
            )
        };
        let whole = &part.whole;
        Self::Part(Part {
            whole: Arc::new(FeatureSet {
                layout: whole.layout.clone(),
                fit: keep(&whole.fit),
                validation: whole.validation.clone(),
                test: whole.test.clone(),
                fit_scoring: whole.fit_scoring.as_ref().map(keep),
                mixed_targets: whole.mixed_targets,
                rows: whole.rows.clone(),
            }),
            ..part.clone()
        })
    }

    /// Marks reach the next node only. The rows of a chain stay its rows.
    pub(super) fn after_transform(&self) -> Self {
        match self {
            Self::Part(part) => Self::Part(part.clone()),
            _ => Self::Every,
        }
    }
}

impl FeatureSet {
    /// Training, validation and test rows.
    fn views(&self) -> [Option<&NumericView>; 3] {
        [
            Some(&self.fit),
            self.validation.as_ref(),
            self.test.as_ref(),
        ]
    }

    /// These features without the copies of the training rows, when the fit has some.
    pub(super) fn measured(&self) -> Option<Self> {
        let raw = self.fit_scoring.as_ref()?;
        let copies = self.fit.sample_ids.get(raw.sample_ids.len()..)?;
        let copied = |id: &SampleId| self.layout.copied_row(id).is_some();
        let copied = !copies.is_empty() && copies.iter().all(copied);
        copied.then(|| Self {
            layout: self.layout.clone(),
            fit: raw.clone(),
            validation: self.validation.clone(),
            test: self.test.clone(),
            fit_scoring: None,
            mixed_targets: self.mixed_targets,
            rows: RowUse::Every,
        })
    }
}

/// The rows that one chain takes.
#[derive(Clone, PartialEq)]
enum RowKey {
    Kept(bool),
    Value { column: String, values: Vec<String> },
}

/// One node of a chain: the name of its branch and the rows that it takes.
pub(super) struct RowBranch {
    name: String,
    key: RowKey,
}

pub(super) fn row_branches(graph: &GraphSpec) -> Result<BTreeMap<NodeId, RowBranch>> {
    let mut branches = BTreeMap::new();
    for node in &graph.nodes {
        let Some(view) = node.metadata.get("dsl_branch_view_plan") else {
            continue;
        };
        let view: BranchViewPlan = serde_json::from_value(view.clone())?;
        let selector = &view.selector;
        let (tags, metadata) = (&selector.tags, &selector.metadata);
        let plain = selector.source_ids.is_empty() && selector.filter.is_none();
        let key = match (tags.as_slice(), metadata.iter().next()) {
            // The scheduler reads a selector of sources itself.
            ([], None) if selector.filter.is_none() => continue,
            ([mark], None) if plain && mark == ROW_MARK_KEPT => RowKey::Kept(true),
            ([mark], None) if plain && mark == ROW_MARK_FLAGGED => RowKey::Kept(false),
            ([_, ..], None) if plain => {
                return Err(invalid(format!(
                    "has no filter that gives the marks {tags:?}"
                )))
            }
            ([], Some((column, value)))
                if plain && metadata.len() == 1 && !(value.is_null() || value.is_object()) =>
            {
                let values = match value {
                    serde_json::Value::Array(values) => values.as_slice(),
                    value => std::slice::from_ref(value),
                };
                RowKey::Value {
                    column: column.clone(),
                    values: values.iter().filter_map(CellText::cell_text).collect(),
                }
            }
            _ => {
                return Err(DagMlError::RuntimeValidation(format!(
                    "no native controller reads the row selector of branch `{}`: {}",
                    view.branch_id,
                    serde_json::to_string(selector)?
                )))
            }
        };
        let name = view.branch_id;
        branches.insert(node.id.clone(), RowBranch { name, key });
    }
    Ok(branches)
}

fn invalid(reason: String) -> DagMlError {
    DagMlError::RuntimeValidation(format!("a branch by filter or by tag {reason}"))
}

impl RowKey {
    fn invalid(&self, reason: String) -> DagMlError {
        match self {
            Self::Kept(_) => invalid(reason),
            Self::Value { column, .. } => invalid_by(column, reason),
        }
    }
}

fn invalid_by(column: &str, reason: String) -> DagMlError {
    DagMlError::RuntimeValidation(format!("a branch by metadata `{column}` {reason}"))
}

/// The labels of all rows of a run, for the columns that its branches read. Each
/// row must have the text of one chain.
fn row_labels(
    branches: &BTreeMap<NodeId, RowBranch>,
    relations: &[&SampleRelationSet],
) -> Result<RowLabels> {
    let mut labels = RowLabels::new();
    let mut groups = BTreeMap::<&String, BTreeSet<&str>>::new();
    for branch in branches.values() {
        if let RowKey::Value { column, values } = &branch.key {
            let values = values.iter().map(String::as_str);
            groups.entry(column).or_default().extend(values);
        }
    }
    for (column, groups) in groups {
        let records = relations.iter().flat_map(|set| &set.records);
        if !records.clone().any(|row| row.metadata.contains_key(column)) {
            let reason = "needs this metadata column";
            return Err(invalid_by(column, reason.into()));
        }
        let rows = RowTexts::of(column, records.clone());
        let words = rows.texts.words().iter();
        let known = words.map(|word| groups.contains(&**word));
        let known = known.collect::<Vec<_>>();
        let (mut first, mut lost) = (HashMap::new(), BTreeSet::new());
        for (place, record) in records.enumerate() {
            let (id, code) = (&record.sample_id, rows.texts.rows()[place]);
            // Two records of one row say the same.
            let mut same = || *first.entry(id).or_insert(code) == code;
            match rows.texts.text(place) {
                Some(_) if known[code as usize] && same() => {}
                Some(value) => drop(lost.insert(format!("`{id}` of `{value}`"))),
                None => drop(lost.insert(format!("`{id}` without a value"))),
            }
        }
        if !lost.is_empty() {
            let count = lost.len();
            let shown = lost.into_iter().take(10).collect::<Vec<_>>().join(", ");
            let known = groups.iter().map(|group| format!("`{group}`"));
            let known = known.collect::<Vec<_>>().join(", ");
            return Err(invalid_by(column, format!("has no group for {count} row(s): {shown}. The groups of the training rows are {known}")));
        }
        labels.insert(column.clone(), rows);
    }
    Ok(labels)
}

impl SharedState {
    /// Whether the node is in a chain that takes some of the rows.
    pub(super) fn takes_rows(&self, task: &NodeTask) -> bool {
        self.row_branch(task).is_some()
    }

    /// Whether a branch of the run separates the rows by the marks of a filter.
    fn reads_marks(&self) -> bool {
        let mut branches = self.row_branches.iter().flat_map(BTreeMap::values);
        branches.any(|branch| matches!(branch.key, RowKey::Kept(_)))
    }

    /// The labels of the current rows.
    pub(super) fn row_labels(&self) -> Result<Arc<RowLabels>> {
        let labels = self.row_labels.read();
        Ok(labels.map_err(|_| lock_poisoned("row branch"))?.clone())
    }

    fn row_branch(&self, task: &NodeTask) -> Option<&RowBranch> {
        self.row_branches.as_ref()?.get(&task.node_plan.node_id)
    }

    /// The input of a node: for the first node of a chain, the rows of that chain.
    pub(super) fn take_rows(
        &self,
        task: &NodeTask,
        features: Arc<FeatureSet>,
    ) -> Result<Arc<FeatureSet>> {
        let Some(branch) = self.row_branch(task) else {
            return Ok(features);
        };
        if let RowUse::Part(part) = &features.rows {
            if part.key != branch.key {
                let reason = format!("`{}` cannot read the rows of another branch", branch.name);
                return Err(DagMlError::RuntimeValidation(reason));
            }
            return Ok(features);
        }
        let raw = features.fit_scoring.as_ref();
        let labels = self.row_labels()?;
        let labels = match &branch.key {
            RowKey::Value { column, values } => labels.get(column).map(|labels| {
                let words = labels.texts.words().iter();
                let taken = words.map(|word| values.iter().any(|value| **value == **word));
                (labels, taken.collect::<Vec<_>>())
            }),
            RowKey::Kept(_) => None,
        };
        // A copy goes with the row that it comes from.
        let layout = &features.layout;
        let takes = |id: &SampleId| match (&branch.key, &features.rows) {
            (RowKey::Kept(kept), RowUse::Marked(marks)) => Ok(marks[layout.key(id)] == *kept),
            (RowKey::Kept(_), _) => Err(invalid("needs the marks of its filter".into())),
            (RowKey::Value { column, .. }, _) => {
                let code = labels.as_ref().and_then(|(labels, taken)| {
                    let place = *labels.places.get(layout.key(id))?;
                    Some((labels.texts.rows()[place as usize], taken))
                });
                let lost = || invalid_by(column, format!("has no relation for the row `{id}`"));
                let (code, taken) = code.ok_or_else(lost)?;
                Ok(taken.get(code as usize) == Some(&true))
            }
        };
        let mut views = Vec::with_capacity(4);
        for rows in features.views().into_iter().chain([raw]) {
            let take = rows.map(|rows| {
                rows.sample_ids
                    .iter()
                    .map(takes)
                    .collect::<Result<Vec<_>>>()
            });
            views.push(
                rows.zip(take.transpose()?)
                    .map(|(rows, take)| keep_rows(rows, &take)),
            );
        }
        let taken = views.pop().flatten();
        let (test, validation) = (views.pop().flatten(), views.pop().flatten());
        let fit = views.pop().flatten();
        let own = fit.filter(|rows| task.phase == Phase::Predict || !rows.sample_ids.is_empty());
        let rows = RowUse::Part(Part {
            whole: Arc::clone(&features),
            key: branch.key.clone(),
            borrowed: own.is_none(),
        });
        let fit_scoring = own.as_ref().map_or_else(|| raw.cloned(), |_| taken);
        Ok(Arc::new(FeatureSet {
            layout: features.layout.clone(),
            fit: own.unwrap_or_else(|| features.fit.clone()),
            validation,
            test,
            fit_scoring,
            mixed_targets: features.mixed_targets,
            rows,
        }))
    }

    /// Whether the model of `task` is the one of a group, or of a source. Such a model never
    /// fits the other rows.
    pub(super) fn is_group_model(&self, task: &NodeTask, features: &FeatureSet) -> Result<bool> {
        let part = match &features.rows {
            RowUse::Part(part) => part,
            RowUse::OfSource(_) => return Ok(true),
            _ => return Ok(false),
        };
        if let (true, RowKey::Value { values, .. }) = (part.borrowed, &part.key) {
            let value = values.join("`, `");
            let fit = task.fold_id.as_ref().map_or("the refit", |id| id.as_str());
            return Err(part.key.invalid(format!("fits one model for each group, and `{value}` keeps no training row in {fit} after the steps before the branch")));
        }
        Ok(true)
    }

    /// Remember a step that learned from the rows of the other branch. A step
    /// that learns nothing from the rows is the same with any of them.
    pub(super) fn note_borrowed_fit(
        &self,
        task: &NodeTask,
        method: &NativeMethod,
        features: &FeatureSet,
    ) {
        let borrowed = matches!(&features.rows, RowUse::Part(part) if part.borrowed);
        let learns = method.learns_rows();
        if let Some(branch) = self.row_branch(task).filter(|_| borrowed && learns) {
            let fit = task.fold_id.as_ref().map_or("refit", |id| id.as_str());
            let source = match &branch.key {
                RowKey::Kept(_) => "that the filter sends to it".to_string(),
                RowKey::Value { column, values } => {
                    format!("with the `{column}` `{}`", values.join("`, `"))
                }
            };
            let name = &branch.name;
            let note = RunNote::BorrowedFit {
                branch: format!("branch `{name}` learn from the training rows {source}"),
                fit: format!("{fit} ({} rows)", features.fit.sample_ids.len()),
            };
            note.add();
        }
    }
}

impl SharedState {
    /// Remember a model whose `predict_proba` is no distribution over its classes.
    pub(super) fn note_left_out(&self, task: &NodeTask, method: &NodeMethod) -> Result<()> {
        let id = method.method_id.as_str();
        let name = id.rsplit_once('.').map_or(id, |(_, name)| name);
        self.left_out
            .lock()
            .map_err(|_| lock_poisoned("class probabilities"))?
            .entry(name.to_string())
            .or_default()
            .insert(fit_place(task.fold_id.as_ref().map(|id| id.as_str())));
        Ok(())
    }
}

impl FeatureStore {
    /// Give the branches by metadata the relations of every row of the run,
    /// before the first fit or before each prediction.
    pub(crate) fn bind_rows(&self, relations: &[&SampleRelationSet]) -> Result<()> {
        if let Some(branches) = &self.0.row_branches {
            let mut labels = row_labels(branches, relations)?;
            // New rows need no value: the copies are made in a fit.
            let steps = self.0.augmentations.iter();
            for column in steps.filter_map(|step| step.balance.as_ref()) {
                let records = relations.iter().flat_map(|set| &set.records);
                labels.insert(column.clone(), RowTexts::of(column, records));
            }
            let bound = self.0.row_labels.write();
            *bound.map_err(|_| lock_poisoned("row branch"))? = Arc::new(labels);
        }
        Ok(())
    }

    /// Give the steps the facts of the rows of the next prediction.
    pub(crate) fn bind_operands(
        &self,
        operands: MethodsOperandBindings,
        masked: Option<SampleId>,
    ) -> Result<()> {
        let bound = self.0.operands.write();
        *bound.map_err(|_| lock_poisoned("data operands"))? = (operands, masked);
        Ok(())
    }

    /// One warning for each branch that had a fit without rows of its own, and those of
    /// the augmentation steps.
    pub(crate) fn warnings(&self) -> Result<Vec<String>> {
        let fits = self.0.borrowed_fits.lock();
        let fits = fits.map_err(|_| lock_poisoned("row branch"))?;
        let warning = |(branch, fits): (&String, &BTreeSet<String>)| {
            let names = fits.iter().cloned().collect::<Vec<_>>().join(", ");
            format!("The steps of {branch}. {} fit(s) have none: {names}. There they learn from all training rows, and the predictions for the rows of this branch are extrapolations.", fits.len())
        };
        let steps = self.0.augmentations.iter();
        let steps = steps.filter_map(SampleAugmentation::warning);
        let notice = crate::methods::host::host_session();
        let notice = notice.and_then(|session| session.notice());
        let left_out = self.0.left_out.lock();
        let left_out = left_out.map_err(|_| lock_poisoned("class probabilities"))?;
        let left_out = left_out.iter().map(|(name, places)| {
            let places = places.iter().cloned().collect::<Vec<_>>().join(", ");
            format!("The class probabilities of {name} are left out: {places}. Its `predict_proba` must give one column for each class of `classes_`, and rows that sum to one. The predicted classes are kept, and an average over the folds counts votes.")
        });
        let warnings = fits.iter().map(warning).chain(steps).chain(notice);
        let components = self.0.components.lock();
        let components = components.map_err(|_| lock_poisoned("components"))?;
        let components = components.iter().map(|((name, found), fits)| {
            let asked = Vec::from_iter(fits.asked.iter().map(ToString::to_string)).join(", ");
            let places = Vec::from_iter(fits.places.iter().cloned()).join(", ");
            let most = (*found).max(1);
            format!("{name}(n_components={asked}) finds only {found} component{} in its training rows: {places}. The others are rounding errors, so its predictions can be very wrong. Use n_components={most} or less. For example, SNV leaves one component less than there are bands.", if *found == 1 { "" } else { "s" })
        });
        let notes = self.0.host_notes.lock();
        let notes = notes.map_err(|_| lock_poisoned("notes of the host"))?;
        let warnings = warnings.chain(left_out).chain(components);
        let warnings = warnings.chain(notes.iter().cloned());
        Ok(warnings.collect::<BTreeSet<_>>().into_iter().collect())
    }
}

impl MethodsEstimatorController {
    /// A filter in a `tag` step: it marks the rows and passes all of them. A
    /// filter that needs y or that has no stored state counts the flagged
    /// training rows only; DAG-ML refuses to route rows with it.
    pub(super) fn tag(
        &self,
        task: &NodeTask,
        method: &NodeMethod,
        features: &FeatureSet,
    ) -> Result<NodeResult> {
        if self.shared.row_branches.is_none() {
            return Err(invalid("needs the signed graph of its run".into()));
        }
        let stores = self.id.as_str() == N4M_TAG_CONTROLLERS[0];
        // Without a branch that reads its marks, a tag only counts the training rows.
        let marks_new_rows = stores && self.shared.reads_marks();
        let context = Context::new().map_err(|error| native_error("context_create", error))?;
        let mut artifact = None;
        let mut metrics = BTreeMap::new();
        let mut marks = BTreeMap::new();
        let mut scores = Scores::default();
        // It judges the measured rows. A copy has the mark of its row.
        let measured = features.measured();
        let judged = measured.as_ref().unwrap_or(features);
        let estimator = match task.phase {
            Phase::FitCv | Phase::Refit => {
                let mut estimator =
                    method.fit(&context, &judged.fit, &judged.layout, task.into())?;
                if !marks_new_rows {
                    estimator.leave_unread();
                }
                if task.stores_model() && stores {
                    artifact = Some(self.refit_artifact(task, &context, &estimator, method)?);
                }
                Some(estimator)
            }
            Phase::Predict if marks_new_rows => {
                Some(self.hydrated_estimator(task, &context, method)?)
            }
            Phase::Predict => None,
            phase => return Err(unsupported_phase(task, phase)),
        };
        if let Some(estimator) = &estimator {
            let mark = |rows: &NumericView| {
                refuse_missing(&method.info, &features.layout, &rows.x)?;
                estimator.mask(&context, &features.layout, rows, None)
            };
            let fit = match marks_new_rows {
                true => mark(&judged.fit)?,
                false => self.kept_training_rows(task, method, judged, &context, estimator)?,
            };
            if task.phase != Phase::Predict {
                let flagged = fit.iter().filter(|kept| !**kept).count();
                metrics.insert("native_flagged_rows".to_string(), flagged as f64);
            }
            if marks_new_rows {
                marks.extend(judged.fit.sample_ids.iter().cloned().zip(fit));
                if let Some(rows) = &features.validation {
                    marks.extend(rows.sample_ids.iter().cloned().zip(mark(rows)?));
                }
                if let Some(rows) = &features.test {
                    let (kept, _) = scores.on_test_rows(task, rows, &features.fit, mark)?;
                    marks.extend(rows.sample_ids.iter().cloned().zip(kept));
                }
            }
        }
        let output = Arc::new(FeatureSet {
            layout: features.layout.clone(),
            fit: features.fit.clone(),
            validation: features.validation.clone(),
            test: features.test.clone(),
            fit_scoring: features.fit_scoring.clone(),
            mixed_targets: features.mixed_targets,
            rows: match marks_new_rows {
                true => RowUse::Marked(marks),
                false => RowUse::Every,
            },
        });
        let outputs = BTreeMap::from([("x_out".to_string(), self.emit_features(task, output)?)]);
        let mut result = self.result(task, method, outputs, scores, artifact)?;
        result.lineage.metrics = metrics;
        Ok(result)
    }
}

/// Put the rows of the chains back in the order of the input of the branch. `None`
/// when the inputs are not the chains of a branch that separates the rows.
pub(super) fn join_rows<'a>(inputs: &'a [Arc<FeatureSet>]) -> Result<Option<FeatureSet>> {
    let mut chains = Vec::with_capacity(inputs.len());
    for input in inputs {
        if let RowUse::Part(part) = &input.rows {
            chains.push((part, input));
        }
    }
    let Some((first, _)) = chains.first().copied() else {
        return Ok(None);
    };
    let whole = &first.whole;
    let ids = |rows: &FeatureSet| rows.views().map(|rows| rows.map(|r| r.sample_ids.clone()));
    let own = |(i, (part, _)): (usize, &(&Part, _))| {
        chains[..i].iter().all(|(other, _)| other.key != part.key)
            && match (&first.key, &part.key) {
                (RowKey::Kept(_), RowKey::Kept(_)) => Arc::ptr_eq(&part.whole, whole),
                // Each chain can read the dataset itself.
                (RowKey::Value { column: a, .. }, RowKey::Value { column: b, .. }) => {
                    a == b && ids(&part.whole) == ids(whole)
                }
                _ => false,
            }
    };
    let marked = matches!(first.key, RowKey::Kept(_));
    if chains.len() != inputs.len()
        || (marked && chains.len() != 2)
        || !chains.iter().enumerate().all(own)
    {
        let count = if marked { "two " } else { "" };
        let reason = format!("joins its own {count}chains and nothing else");
        return Err(first.key.invalid(reason));
    }
    let error = |reason| first.key.invalid(reason);
    let named = |key: &RowKey| match key {
        RowKey::Kept(true) => "the branch of the kept rows".to_string(),
        RowKey::Kept(false) => "the branch of the flagged rows".to_string(),
        RowKey::Value { values, .. } => format!("the group `{}`", values.join("`, `")),
    };
    chains.sort_by_key(|(part, _)| part.key == RowKey::Kept(false));
    // To predict, a chain can have no row: its number of columns is then unknown.
    let mut known: Option<(&RowKey, usize, Layout)> = None;
    for (part, chain) in &chains {
        let cols = chain.fit.x.cols;
        known = match known {
            known if chain.fit.x.rows == 0 => known,
            None => Some((&part.key, cols, chain.layout.clone())),
            Some((key, a, _)) if a != cols => {
                return Err(error(format!(
                    "cannot put the rows together: {} gives {a} columns, {} {cols}",
                    named(key),
                    named(&part.key)
                )));
            }
            Some((key, cols, layout)) => {
                Some((key, cols, Layout::rows_joined(&layout, &chain.layout)?))
            }
        };
    }
    let (cols, layout) = match known {
        Some((_, cols, layout)) => (cols, layout),
        None => (whole.fit.x.cols, chains[chains.len() - 1].1.layout.clone()),
    };
    // The last partition holds the training rows as their score reads them.
    let view = |set: &'a FeatureSet, partition: usize| match set.views().get(partition) {
        Some(rows) => *rows,
        None => set.fit_scoring.as_ref().or(Some(&set.fit)),
    };
    let place = |partition: usize| {
        let Some(all) = view(whole, partition) else {
            return Ok(None);
        };
        // The training rows of a chain that has none are the rows of the others.
        let own = chains
            .iter()
            .filter(|(part, _)| matches!(partition, 1 | 2) || !part.borrowed);
        let mut rows = own
            .filter_map(|(_, chain)| view(chain, partition))
            .map(|rows| {
                rows.sample_ids
                    .iter()
                    .zip(rows.x.values.chunks(cols))
                    .peekable()
            })
            .collect::<Vec<_>>();
        let mut values = Vec::with_capacity(all.sample_ids.len() * cols);
        for id in &all.sample_ids {
            let mut found = rows
                .iter_mut()
                .filter_map(|rows| rows.next_if(|(row, _)| *row == id));
            match (found.next(), found.next()) {
                (Some((_, row)), None) => values.extend_from_slice(row),
                (None, _) => return Err(error(format!("lost the row `{id}`"))),
                _ => return Err(error(format!("has the row `{id}` twice"))),
            }
        }
        if rows.iter_mut().any(|rows| rows.next().is_some()) {
            return Err(error("has rows that its input does not hold".into()));
        }
        let rows = all.sample_ids.len();
        let rows = with_features(
            all,
            NumericMatrix {
                values: values.into(),
                rows,
                cols,
            },
        );
        rows.validate("feature join output", false)?;
        Ok(Some(rows))
    };
    Ok(Some(FeatureSet {
        fit: place(0)?.expect("a feature set has training rows"),
        validation: place(1)?,
        test: place(2)?,
        fit_scoring: match chains.iter().any(|(_, chain)| chain.fit_scoring.is_some()) {
            true => place(3)?,
            false => None,
        },
        layout,
        mixed_targets: whole.mixed_targets,
        rows: RowUse::Every,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every selector is read whole or refused.
    #[test]
    fn a_selector_that_no_controller_reads_is_refused() {
        let node = |selector: serde_json::Value| {
            let graph = serde_json::json!({
                "id": "graph", "edges": [], "interface": {"inputs": [], "outputs": []},
                "nodes": [{"id": "transform:a", "kind": "transform", "operator": "n4m:a",
                    "ports": {"inputs": [], "outputs": []},
                    "metadata": {"dsl_branch_view_plan": {
                        "view_id": "view:a", "branch_id": "a", "mode": "separation", "selector": selector,
                    }}}],
            });
            row_branches(&serde_json::from_value(graph).unwrap())
        };
        let names = |selector| node(selector).unwrap().len();
        assert_eq!(names(serde_json::json!({"source_ids": ["nir"]})), 0);
        for site in [
            serde_json::json!("A"),
            serde_json::json!(1),
            serde_json::json!(["A", 1]),
        ] {
            assert_eq!(names(serde_json::json!({"metadata": {"site": site}})), 1);
        }
        for selector in [
            serde_json::json!({"filter": {"column": "site"}}),
            serde_json::json!({"metadata": {"site": "A", "batch": "B"}}),
            serde_json::json!({"metadata": {"site": null}}),
            serde_json::json!({"metadata": {"site": "A"}, "tags": ["kept"]}),
            serde_json::json!({"metadata": {"site": "A"}, "source_ids": ["nir"]}),
            serde_json::json!({"tags": ["kept"], "filter": {"column": "site"}}),
        ] {
            let error = node(selector).err().expect("refused").to_string();
            assert!(error.contains("no native controller reads"), "{error}");
        }
    }
}

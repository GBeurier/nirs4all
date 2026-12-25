//! Branches by filter and by tag. DAG-ML lowers them to one `tag` node, one
//! chain of transforms for each mark and one feature join.
//!
//! The filter fits on the training rows of the fit and marks every row from X
//! alone. The marks stay with the output handle of the tag node, so they belong
//! to one variant, one fold and one phase. The first node of a chain takes the
//! rows of its mark, and the join puts the rows back in the order of the tag node.

use super::*;
use dag_ml_core::{BranchViewPlan, GraphSpec, NodeId, SampleId, ROW_MARK_FLAGGED, ROW_MARK_KEPT};

/// What a feature set is in a branch by filter or by tag.
pub(super) enum RowUse {
    /// All the rows of the task, without marks.
    Every,
    /// Output of a tag node: true for each row that the filter keeps.
    Marked(BTreeMap<SampleId, bool>),
    /// The rows of one chain of the branch.
    Part(Part),
}

#[derive(Clone)]
pub(super) struct Part {
    /// Output of the tag node: every row, with its mark.
    whole: Arc<FeatureSet>,
    kept: bool,
    /// The filter sends no training row here: `fit` holds all of them, and none
    /// goes to the join.
    borrowed: bool,
}

impl RowUse {
    /// The rows of the tag node, when this set holds some of them.
    pub(super) fn whole(&self) -> Option<&Arc<FeatureSet>> {
        match self {
            Self::Part(part) => Some(&part.whole),
            _ => None,
        }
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
}

/// One node of a chain: the name of its branch and the mark that it takes.
pub(super) struct RowBranch {
    name: String,
    kept: bool,
}

pub(super) fn row_branches(graph: &GraphSpec) -> Result<BTreeMap<NodeId, RowBranch>> {
    let mut branches = BTreeMap::new();
    for node in &graph.nodes {
        let Some(view) = node.metadata.get("dsl_branch_view_plan") else {
            continue;
        };
        let view: BranchViewPlan = serde_json::from_value(view.clone())?;
        let kept = match view.selector.tags.as_slice() {
            [] => continue,
            [mark] if mark == ROW_MARK_KEPT => true,
            [mark] if mark == ROW_MARK_FLAGGED => false,
            tags => {
                return Err(invalid(format!(
                    "has no filter that gives the marks {tags:?}"
                )))
            }
        };
        let name = view.branch_id;
        branches.insert(node.id.clone(), RowBranch { name, kept });
    }
    Ok(branches)
}

fn invalid(reason: String) -> DagMlError {
    DagMlError::RuntimeValidation(format!("a branch by filter or by tag {reason}"))
}

impl SharedState {
    fn row_branch(&self, task: &NodeTask) -> Option<&RowBranch> {
        self.row_branches.as_ref()?.get(&task.node_plan.node_id)
    }

    /// The input of a node: for the first node of a chain, the rows of its mark.
    pub(super) fn take_rows(
        &self,
        task: &NodeTask,
        features: Arc<FeatureSet>,
    ) -> Result<Arc<FeatureSet>> {
        let (Some(branch), None) = (self.row_branch(task), features.rows.whole()) else {
            return Ok(features);
        };
        let RowUse::Marked(marks) = &features.rows else {
            return Err(invalid("needs the marks of its filter".into()));
        };
        if features.fit_scoring.is_some() {
            return Err(invalid("cannot follow a training augmentation".into()));
        }
        let [fit, validation, test] = features.views().map(|rows| {
            let rows = rows?;
            let take = rows.sample_ids.iter().map(|id| marks[id] == branch.kept);
            Some(keep_rows(rows, &take.collect::<Vec<_>>()))
        });
        let own = fit.filter(|rows| task.phase == Phase::Predict || !rows.sample_ids.is_empty());
        let rows = RowUse::Part(Part {
            whole: Arc::clone(&features),
            kept: branch.kept,
            borrowed: own.is_none(),
        });
        Ok(Arc::new(FeatureSet {
            layout: features.layout.clone(),
            fit: own.unwrap_or_else(|| features.fit.clone()),
            validation,
            test,
            fit_scoring: None,
            mixed_targets: features.mixed_targets,
            rows,
        }))
    }

    /// Remember a step that learned from the rows of the other branch. A step
    /// that learns nothing from the rows is the same with any of them.
    pub(super) fn note_borrowed_fit(
        &self,
        task: &NodeTask,
        method: &NativeMethod,
        features: &FeatureSet,
    ) -> Result<()> {
        let borrowed = matches!(&features.rows, RowUse::Part(part) if part.borrowed);
        let learns = !["", "width"].contains(&method.state_format.as_str());
        if let Some(branch) = self.row_branch(task).filter(|_| borrowed && learns) {
            let fit = task.fold_id.as_ref().map_or("refit", |id| id.as_str());
            let fits = self.borrowed_fits.lock();
            fits.map_err(|_| lock_poisoned("row branch"))?
                .entry(branch.name.clone())
                .or_default()
                .insert(format!("{fit} ({} rows)", features.fit.sample_ids.len()));
        }
        Ok(())
    }
}

impl FeatureStore {
    /// One warning for each branch that had a fit without rows of its own.
    pub(crate) fn warnings(&self) -> Result<Vec<String>> {
        let fits = self.0.borrowed_fits.lock();
        let fits = fits.map_err(|_| lock_poisoned("row branch"))?;
        let warning = |(branch, fits): (&String, &BTreeSet<String>)| {
            let names = fits.iter().cloned().collect::<Vec<_>>().join(", ");
            format!("The steps of branch `{branch}` learn from the training rows that the filter sends to it. {} fit(s) have none: {names}. There they learn from all training rows, and the predictions for the rows of this branch are extrapolations.", fits.len())
        };
        Ok(fits.iter().map(warning).collect())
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
        let marks_new_rows = self.id.as_str() == N4M_TAG_CONTROLLERS[0];
        let context = Context::new().map_err(|error| native_error("context_create", error))?;
        let mut artifact = None;
        let mut metrics = BTreeMap::new();
        let mut marks = BTreeMap::new();
        let estimator = match task.phase {
            Phase::FitCv | Phase::Refit => {
                let estimator = method.fit(&context, &features.fit, &features.layout, task)?;
                if task.phase == Phase::Refit && marks_new_rows {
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
                let x = matrix(&rows.x)?;
                operator_clock(|| estimator.apply_mask(&context, x, None))
                    .map_err(|error| operator_error("apply_mask", error))
            };
            let fit = match marks_new_rows {
                true => mark(&features.fit)?,
                false => self.kept_training_rows(task, method, features, &context, estimator)?,
            };
            if task.phase != Phase::Predict {
                let flagged = fit.iter().filter(|kept| !**kept).count();
                metrics.insert("native_flagged_rows".to_string(), flagged as f64);
            }
            if marks_new_rows {
                marks.extend(features.fit.sample_ids.iter().cloned().zip(fit));
                for rows in features.views().into_iter().skip(1).flatten() {
                    marks.extend(rows.sample_ids.iter().cloned().zip(mark(rows)?));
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
        let mut result = self.result(task, method, outputs, Scores::default(), artifact)?;
        result.lineage.metrics = metrics;
        Ok(result)
    }
}

/// Put the rows of the two chains back in the order of the tag node. `None` when
/// the inputs are not the chains of a branch by filter or by tag.
pub(super) fn join_rows(inputs: &[Arc<FeatureSet>]) -> Result<Option<FeatureSet>> {
    let Some(whole) = inputs.iter().find_map(|input| input.rows.whole()) else {
        return Ok(None);
    };
    let chain = |mark: bool| {
        inputs.iter().find(|input| {
            matches!(&input.rows, RowUse::Part(part) if part.kept == mark && Arc::ptr_eq(&part.whole, whole))
        })
    };
    let (Some(kept), Some(flagged), 2, RowUse::Marked(marks)) =
        (chain(true), chain(false), inputs.len(), &whole.rows)
    else {
        return Err(invalid("joins its own two chains and nothing else".into()));
    };
    // To predict, a chain can have no row: its number of columns is then unknown.
    let known = [kept, flagged].map(|chain| (chain.fit.x.rows > 0).then_some(chain.fit.x.cols));
    if let [Some(a), Some(b)] = known {
        if a != b {
            return Err(invalid(format!("cannot put the rows together: the branch of the kept rows gives {a} columns, the branch of the flagged rows {b}")));
        }
    }
    let cols = known[0].or(known[1]).unwrap_or(whole.fit.x.cols);
    let place = |partition: usize| {
        let Some(all) = whole.views()[partition] else {
            return Ok(None);
        };
        let mut chains = [flagged, kept].map(|chain| {
            let rows = chain.views()[partition].into_iter();
            rows.flat_map(|rows| rows.sample_ids.iter().zip(rows.x.values.chunks(cols)))
        });
        let mut values = Vec::with_capacity(all.sample_ids.len() * cols);
        for id in &all.sample_ids {
            match chains[usize::from(marks[id])].next() {
                Some((found, row)) if found == id => values.extend_from_slice(row),
                _ => return Err(invalid(format!("lost the row `{id}`"))),
            }
        }
        let rows = all.sample_ids.len();
        let rows = with_features(all, NumericMatrix { values, rows, cols });
        rows.validate("feature join output", false)?;
        Ok(Some(rows))
    };
    Ok(Some(FeatureSet {
        layout: match known {
            [Some(_), Some(_)] => Layout::rows_joined(&kept.layout, &flagged.layout)?,
            [Some(_), None] => kept.layout.clone(),
            _ => flagged.layout.clone(),
        },
        fit: place(0)?.expect("a feature set has training rows"),
        validation: place(1)?,
        test: place(2)?,
        fit_scoring: None,
        mixed_targets: whole.mixed_targets,
        rows: RowUse::Every,
    }))
}

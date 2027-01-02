//! Samples that a source lacks. IO ends each source with one column, its presence: 1 for the
//! samples that it has, 0 for the others, whose cells are 0. A transform on this source learns
//! from the samples that it has, changes them, and leaves the others at 0. The column follows
//! the values to the model.

use super::*;
use dag_ml_core::NodeId;

/// The rows of the only source of these features, without its presence.
pub(super) struct Present {
    pub features: FeatureSet,
    whole: Arc<FeatureSet>,
}

/// The one source of these features, when its last column is its presence.
fn source(features: &FeatureSet) -> Option<&str> {
    match features.layout.sources.as_slice() {
        [source] if source.presence => Some(&source.name),
        _ => None,
    }
}

fn is_present(rows: &NumericView) -> impl Iterator<Item = bool> + '_ {
    let lines = rows.x.values.chunks(rows.x.cols);
    lines.map(|line| line.last() != Some(&0.0))
}

/// The columns before the presence, which these rows end with.
fn values(rows: &NumericView) -> NumericView {
    let cols = rows.x.cols - 1;
    let lines = rows.x.values.chunks(rows.x.cols);
    let x = NumericMatrix {
        values: lines.flat_map(|line| &line[..cols]).copied().collect(),
        rows: rows.x.rows,
        cols,
    };
    with_features(rows, x)
}

/// The same features, with other rows or columns in each view.
fn each_view(features: &FeatureSet, change: impl Fn(&NumericView) -> NumericView) -> FeatureSet {
    FeatureSet {
        layout: features.layout.without_presence(features.fit.x.cols - 1),
        fit: change(&features.fit),
        validation: features.validation.as_ref().map(&change),
        test: features.test.as_ref().map(&change),
        fit_scoring: features.fit_scoring.as_ref().map(&change),
        mixed_targets: features.mixed_targets,
        rows: features.rows.clone(),
    }
}

/// The features for a step that needs every sample of its source, and no presence column.
pub(super) fn complete(node: &NodeId, features: Arc<FeatureSet>) -> Result<Arc<FeatureSet>> {
    let Some(name) = source(&features) else {
        return Ok(features);
    };
    let views = [
        Some(&features.fit),
        features.validation.as_ref(),
        features.test.as_ref(),
    ];
    let absent = views.into_iter().flatten().flat_map(is_present);
    let absent = absent.filter(|present| !present).count();
    if absent > 0 {
        return Err(DagMlError::RuntimeValidation(format!(
            "`{node}` reads the source `{name}` alone, which lacks {absent} sample(s): join the sources before this step, or leave these samples or this source out"
        )));
    }
    Ok(Arc::new(each_view(&features, values)))
}

/// The rows that the source of a model has, without the presence.
pub(super) fn present_rows(task: &NodeTask, features: Arc<FeatureSet>) -> Result<Arc<FeatureSet>> {
    let Some(present) = Present::of(task, &features)? else {
        return Ok(features);
    };
    let rows = features.rows.of_source(&features);
    Ok(Arc::new(FeatureSet {
        rows,
        ..present.features
    }))
}

impl Present {
    pub(super) fn of(task: &NodeTask, features: &Arc<FeatureSet>) -> Result<Option<Self>> {
        let Some(name) = source(features) else {
            return Ok(None);
        };
        let learns = matches!(task.phase, Phase::FitCv | Phase::Refit);
        if learns && !is_present(&features.fit).any(|present| present) {
            return Err(DagMlError::RuntimeValidation(format!(
                "`{}` learns from the source `{name}`, and no training sample{} has it",
                task.node_plan.node_id,
                task.fold_id
                    .as_ref()
                    .map_or(String::new(), |fold| format!(" of the fold `{fold}`"))
            )));
        }
        Ok(Some(Self {
            features: each_view(features, |rows| {
                let present = is_present(rows).collect::<Vec<_>>();
                keep_rows(&values(rows), &present)
            }),
            whole: Arc::clone(features),
        }))
    }

    /// The output of a step on these rows, with the other rows and the presence. It has `width`
    /// columns.
    pub(super) fn put_back(&self, mut output: FeatureSet, width: usize) -> FeatureSet {
        let put = |whole: &NumericView, made: &NumericView| {
            let mut made = made.x.values.chunks(width);
            let mut values = Vec::with_capacity(whole.x.rows * (width + 1));
            for present in is_present(whole) {
                match present {
                    true => values.extend(made.next().into_iter().flatten()),
                    false => values.resize(values.len() + width, 0.0),
                }
                values.push(f64::from(present));
            }
            let x = NumericMatrix {
                values: values.into(),
                rows: whole.x.rows,
                cols: width + 1,
            };
            with_features(whole, x)
        };
        let view = |whole: &Option<NumericView>, made: &Option<NumericView>| {
            Some(put(whole.as_ref()?, made.as_ref()?))
        };
        output.fit = put(&self.whole.fit, &output.fit);
        output.validation = view(&self.whole.validation, &output.validation);
        output.test = view(&self.whole.test, &output.test);
        let raw = self.whole.fit_scoring.as_ref().unwrap_or(&self.whole.fit);
        output.fit_scoring = output.fit_scoring.as_ref().map(|made| put(raw, made));
        output.layout.add_presence(&self.whole.layout);
        output
    }
}

/// Several views of one source keep its presence once, after the last one.
pub(super) fn presence_once(branches: &mut [Arc<FeatureSet>]) {
    for index in 1..branches.len() {
        let [before, next] = [index - 1, index].map(|index| source(&branches[index]));
        if before.is_some() && before == next {
            branches[index - 1] = Arc::new(each_view(&branches[index - 1], values));
        }
    }
}

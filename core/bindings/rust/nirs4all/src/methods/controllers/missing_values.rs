//! Missing values of the features. The operator of a host receives them as NaN. A method of
//! Methods computes with every cell, so it refuses them, but for the filter that counts them.
use super::*;

/// The parameter of the only methods that read missing values.
const COUNTS_MISSING: &str = "max_nan_ratio";

/// The features of a step with `na_policy: replace`: its number stands in each missing cell.
pub(super) fn filled(task: &NodeTask, features: Arc<FeatureSet>) -> Arc<FeatureSet> {
    let Some(fill) = dag_ml_core::missing_value_fill(&task.node_plan.params) else {
        return features;
    };
    let view = |rows: &NumericView| {
        let mut x = rows.x.clone();
        if x.values.iter().any(|cell| cell.is_nan()) {
            let cells = x.values.to_mut().iter_mut();
            cells.for_each(|cell| *cell = if cell.is_nan() { fill } else { *cell });
        }
        with_features(rows, x)
    };
    Arc::new(FeatureSet {
        layout: features.layout.clone(),
        fit: view(&features.fit),
        validation: features.validation.as_ref().map(view),
        test: features.test.as_ref().map(view),
        fit_scoring: features.fit_scoring.as_ref().map(view),
        mixed_targets: features.mixed_targets,
        rows: features.rows.clone(),
    })
}

/// Refuse the missing values of `x` for a method of Methods. The columns are those of `layout`.
pub(super) fn refuse_missing(
    method: &NativeMethod,
    layout: &Layout,
    x: &NumericMatrix,
) -> Result<()> {
    let hosted = method.kind.as_deref() == Some(HOST_METHOD_KIND);
    let counts = method.param(COUNTS_MISSING).is_some();
    if hosted || counts || !x.values.iter().any(|cell| cell.is_nan()) {
        return Ok(());
    }
    let id = &method.method_id;
    let mut found = Vec::new();
    let mut start = 0;
    let whole = [(None, x.cols)];
    let sources = layout.sources.iter();
    let sources = sources.map(|source| (Some(&source.name), source.columns));
    let sources = sources.collect::<Vec<_>>();
    // A step before this one can change the columns.
    let known = sources.iter().map(|(_, columns)| columns).sum::<usize>() == x.cols;
    let sources = match sources.as_slice() {
        [(name, _)] => &[(*name, x.cols)][..],
        several if known => several,
        _ => &whole[..],
    };
    for (name, columns) in sources {
        let lines = x.values.chunks(x.cols);
        let lines = lines.map(|line| &line[start..start + columns]);
        let missing = lines.map(|line| line.iter().filter(|cell| cell.is_nan()).count());
        let missing = missing.filter(|count| *count > 0).collect::<Vec<_>>();
        start += columns;
        if !missing.is_empty() {
            let of = name.map_or(String::new(), |name| format!(" of the source `{name}`"));
            found.push(format!(
                "{} of {} rows{of} have missing values ({} cells)",
                missing.len(),
                x.rows,
                missing.iter().sum::<usize>()
            ));
        }
    }
    let text = format!(
        "{}, and the step `{id}` needs a number in every cell: put an imputer before this step, write `\"na_policy\": \"replace\"` beside it, or leave these rows out",
        found.join(", ")
    );
    Err(DagMlError::RuntimeValidation(text.clone()).caused_by_operator(Some(text)))
}

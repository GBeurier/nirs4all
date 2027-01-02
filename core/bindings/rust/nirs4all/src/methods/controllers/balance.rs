//! The groups that `balance` of a `sample_augmentation` step reads: the classes or the
//! intervals of the target, or the texts of a metadata column. DAG-ML gives the copies.

use super::*;
use dag_ml_core::{BalanceRows, IntervalBalancing, IntervalStrategy, TargetIntervals};

const DISCRETIZER: &str = "preprocessing.resampling.kbins_discretizer";

impl SharedState {
    /// The first `count` rows are the originals of this fit; none are read without `balance`.
    pub(super) fn balance_rows(
        &self,
        context: &Context,
        step: &SampleAugmentation,
        rows: &NumericView,
        count: usize,
    ) -> Result<BalanceRows> {
        let mut found = BalanceRows::default();
        let Some(column) = &step.balance else {
            return Ok(found);
        };
        let Some(y) = rows.y.as_ref().filter(|_| column == "y") else {
            let labels = self.row_labels()?;
            let labels = labels.get(column);
            let label = |id| Some(labels?.text(id)?.to_owned());
            found.labels = rows.sample_ids[..count].iter().map(label).collect();
            if found.labels.iter().any(Option::is_none) {
                return Err(DagMlError::RuntimeValidation(format!(
                    "`balance: {column}` has a row without a text"
                )));
            }
            return Ok(found);
        };
        let masks = rows.y_validity_masks.as_ref();
        let known = |row: &usize| masks.is_none_or(|masks| masks[*row][0]);
        let known = (0..count).filter(known).collect::<Vec<_>>();
        let values = known.iter().map(|row| y.values[*row]).collect::<Vec<_>>();
        let classes = self.learns_classes()?;
        let labels = if classes || values.is_empty() {
            values.clone()
        } else {
            let intervals = step.intervals.clone().unwrap_or_default();
            if intervals.balancing == IntervalBalancing::Value {
                found.values = y.values[..count].iter().map(f64::to_string).collect();
            }
            interval_of(context, &intervals, &values)?
        };
        found.labels = vec![None; count];
        for (row, label) in known.into_iter().zip(labels) {
            found.labels[row] = Some(label.to_string());
        }
        Ok(found)
    }
}

/// The number of the interval of each value, from these values only. A value on a cut is in the
/// interval below it.
fn interval_of(context: &Context, options: &TargetIntervals, values: &[f64]) -> Result<Vec<f64>> {
    let strategy = match options.strategy {
        IntervalStrategy::EqualWidth => "uniform",
        IntervalStrategy::Quantile => "quantile",
    };
    let points = bin_points(context, options.bins, strategy, values)?;
    let interval = |value: &f64| points.partition_point(|point| point < value) as f64;
    Ok(values.iter().map(interval).collect())
}

/// The points between the `count` bins that Methods makes of `values`. The bin of a value is
/// the number of points that are not above it.
pub(crate) fn bin_points(
    context: &Context,
    count: usize,
    strategy: &str,
    values: &[f64],
) -> Result<Vec<f64>> {
    let mut params = Params::new(context, DISCRETIZER).map_err(cut_error)?;
    let count = ParamValue::Int(count as i64);
    params.set("n_bins", &count).map_err(cut_error)?;
    let strategy = ParamValue::Enum(strategy.into());
    params.set("strategy", &strategy).map_err(cut_error)?;
    points_between(context, params, values)
}

fn cut_error(error: n4m::Error) -> DagMlError {
    operator_error("intervals of the target", error)
}

fn points_between(context: &Context, mut params: Params, values: &[f64]) -> Result<Vec<f64>> {
    let edges = ParamValue::Bool(true);
    params.set("return_centers", &edges).map_err(cut_error)?;
    let mut bins = Estimator::new(context, DISCRETIZER, Some(&params)).map_err(cut_error)?;
    let values = MatrixRef::row_major(values, values.len(), 1).map_err(cut_error)?;
    let inputs = FitInputs::new(values);
    bins.fit(context, &inputs).map_err(cut_error)?;
    let learned = bins.fit_result().map_err(cut_error)?;
    let edges = learned.map(|learned| learned.double_matrix("bin_edges"));
    let mut edges = edges
        .transpose()
        .map_err(cut_error)?
        .map_or(Vec::new(), |edges| edges.data);
    edges.pop();
    Ok(edges.split_off(edges.len().min(1)))
}

impl NativeMethod {
    /// The points between the bins that this discretizer learns from `training`.
    pub(crate) fn cut_points(
        &self,
        params: &BTreeMap<String, serde_json::Value>,
        training: &[f64],
    ) -> Result<Vec<f64>> {
        let context = Context::new().map_err(|error| native_error("context", error))?;
        let known = self.procedure_params(&context, params)?;
        if params
            .get("encode")
            .is_some_and(|encode| encode != "ordinal")
        {
            return Err(DagMlError::RuntimeValidation(
                "a target has one number for each class: write `encode: ordinal`".into(),
            ));
        }
        points_between(&context, known, training)
    }
}

//! The groups that `balance` of a `sample_augmentation` step reads: the classes or the
//! intervals of the target, or the texts of a metadata column. DAG-ML gives the copies.

use super::*;
use dag_ml_core::{BalanceRows, IntervalBalancing, IntervalStrategy, TargetIntervals};

const DISCRETIZER: &str = "preprocessing.resampling.kbins_discretizer";
const CUT_POINTS: &str = "preprocessing.resampling.range_discretizer";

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
            let label = |id| labels?.get(id)?.clone();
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
        let classes = self.operands.values().any(|own| !own.classes.is_empty());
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

/// The number of the interval of each value, from these values only.
fn interval_of(context: &Context, options: &TargetIntervals, values: &[f64]) -> Result<Vec<f64>> {
    let strategy = match options.strategy {
        IntervalStrategy::EqualWidth => "uniform",
        IntervalStrategy::Quantile => "quantile",
    };
    let params = [
        ("n_bins", ParamValue::Int(options.bins as i64)),
        ("strategy", ParamValue::Enum(strategy.into())),
    ];
    numbered(context, DISCRETIZER, &params, values)
}

/// The number of the interval of each value between the points `edges`.
pub(crate) fn interval_between(edges: &[f64], values: &[f64]) -> Result<Vec<f64>> {
    let context = Context::new().map_err(|error| native_error("context", error))?;
    let params = [("edges", ParamValue::DoubleArray(edges.to_vec()))];
    numbered(&context, CUT_POINTS, &params, values)
}

impl NativeMethod {
    /// Learn intervals from `training`: the number of the interval of each of `values`, and
    /// the points between the intervals.
    pub(crate) fn learned_intervals(
        &self,
        params: &BTreeMap<String, serde_json::Value>,
        training: &[f64],
        values: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let failed = |error| operator_error("intervals of the target", error);
        let context = Context::new().map_err(|error| native_error("context", error))?;
        let mut params = self.procedure_params(&context, params)?;
        let centers = ParamValue::Bool(true);
        params.set("return_centers", &centers).map_err(failed)?;
        let mut intervals = Estimator::new(&context, &self.method_id, Some(&params));
        let intervals = intervals.as_mut().map_err(|error| failed(error.clone()))?;
        let [learned, asked] = [training, values].map(|values| NumericMatrix {
            rows: values.len(),
            cols: 1,
            values: values.to_vec(),
        });
        intervals
            .fit(&context, &FitInputs::new(matrix(&learned)?))
            .map_err(failed)?;
        let found = intervals.transform(&context, matrix(&asked)?);
        let found = owned(found.map_err(failed)?);
        if found.cols != 1 {
            return Err(DagMlError::RuntimeValidation(
                "a target has one number for each class: write `encode: ordinal`".into(),
            ));
        }
        // Methods gives the middle of each interval, and the first one starts at the minimum.
        let result = intervals.fit_result().map_err(failed)?;
        let centers = result.map(|result| result.double_matrix("bin_centers"));
        let centers = centers.transpose().map_err(failed)?;
        let mut point = training.iter().copied().fold(f64::INFINITY, f64::min);
        let points = centers.into_iter().flat_map(|centers| centers.data);
        let mut points = points
            .map(|center| {
                point = 2.0 * center - point;
                point
            })
            .collect::<Vec<_>>();
        points.pop();
        Ok((found.values, points))
    }
}

fn numbered(
    context: &Context,
    method: &str,
    options: &[(&str, ParamValue)],
    values: &[f64],
) -> Result<Vec<f64>> {
    let failed = |error| operator_error("intervals of the target", error);
    let mut params = Params::new(context, method).map_err(failed)?;
    for (name, value) in options {
        params.set(name, value).map_err(failed)?;
    }
    let mut intervals = Estimator::new(context, method, Some(&params)).map_err(failed)?;
    let values = NumericMatrix {
        rows: values.len(),
        cols: 1,
        values: values.to_vec(),
    };
    let values = matrix(&values)?;
    let inputs = FitInputs::new(values);
    intervals.fit(context, &inputs).map_err(failed)?;
    let found = intervals.transform(context, values).map_err(failed)?;
    Ok(owned(found).values)
}

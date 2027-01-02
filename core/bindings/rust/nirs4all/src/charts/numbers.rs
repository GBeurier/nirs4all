//! The numbers that a chart needs from Methods.
use dag_ml_core::ProcedureOutput;
use serde_json::{json, Value};

use super::{range, Result};
use crate::procedure_charts::{run_typed_procedure, MethodRoles};

fn column(operator: &str, params: Value, x: &[f64], groups: Option<Vec<i64>>) -> Result<Vec<f64>> {
    let params = serde_json::from_value(params).map_err(|error| error.to_string())?;
    let mut roles = MethodRoles::default();
    roles.groups = groups;
    let entries = run_typed_procedure(operator, &params, x, x.len(), 1, &roles)
        .map_err(|error| format!("this chart needs the Methods library: {error}"))?;
    let matrix = entries.into_iter().find_map(|entry| match entry {
        ProcedureOutput::DoubleMatrix { values, .. } => Some(values.concat()),
        _ => None,
    });
    let matrix = matrix.ok_or(format!("{operator} gave no matrix"))?;
    Ok(matrix.into_iter().map(|value| value.0).collect())
}

pub(super) fn quantiles(values: &[f64], probabilities: &[f64]) -> Result<Vec<f64>> {
    let (name, params) = (
        "n4m:utilities.finite_column_quantiles",
        json!({"probabilities": probabilities}),
    );
    column(name, params, values, None)
}

pub(super) fn mean(values: &[f64]) -> Result<f64> {
    let groups = Some(vec![0; values.len()]);
    Ok(column("n4m:diagnostics.group_means", json!({}), values, groups)?[0])
}

pub(super) struct Summary {
    pub count: usize,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    /// Of a sample: the sum of squares over `count - 1`.
    pub deviation: f64,
    pub quartiles: [f64; 3],
}

/// The summary of these values, or none without a value.
pub(super) fn summary(values: &[f64]) -> Result<Option<Summary>> {
    if values.is_empty() {
        return Ok(None);
    }
    let made = n4m::Context::new().and_then(|ctx| n4m::preflight::summary(&ctx, values, None));
    let [count, min, max, mean, deviation, low, median, high] =
        made.map_err(|error| format!("this chart needs the Methods library: {error}"))?;
    Ok(Some(Summary {
        count: count as usize,
        min,
        max,
        mean,
        deviation,
        quartiles: [low, median, high],
    }))
}

/// The place of each row on the first principal components, and the share of the variance that
/// each one explains.
pub(super) fn principal_places(
    x: &[f64],
    rows: usize,
    components: usize,
) -> Result<(Vec<Vec<f64>>, Vec<f64>)> {
    let cols = x.len() / rows.max(1);
    if rows <= components || cols < components {
        let least = components + 1;
        return Err(format!(
            "this chart needs {least} training rows and {components} columns"
        ));
    }
    let pca = n4m::Context::new().and_then(|ctx| {
        let x = n4m::MatrixRef::row_major(x, rows, cols)?;
        n4m::preflight::pca(&ctx, x, components as i32)
    });
    let pca = pca.map_err(|error| error.to_string())?;
    let scores = pca.scores.data.chunks(components).map(<[f64]>::to_vec);
    let share = |at: usize| pca.eigenvalues[at] / pca.full_moments[0];
    Ok((scores.collect(), (0..components).map(share).collect()))
}

/// The scores of the rows on their first principal components.
pub(super) fn principal_scores(rows: &[Vec<f64>], components: usize) -> Result<Vec<Vec<f64>>> {
    let cols = rows.first().map_or(0, Vec::len);
    let pca = n4m::Context::new().and_then(|ctx| {
        let flat = rows.concat();
        let x = n4m::MatrixRef::row_major(&flat, rows.len(), cols)?;
        n4m::preflight::pca(&ctx, x, components as i32)
    });
    let scores = pca.map_err(|error| error.to_string())?.scores.data;
    Ok(scores.chunks(components).map(<[f64]>::to_vec).collect())
}

/// Equal intervals over the range of all `sets`: the centres, the width, and the number of
/// values of each set in each interval.
pub(super) fn bins(sets: &[Vec<f64>], count: usize) -> Result<(Vec<f64>, f64, Vec<Vec<f64>>)> {
    let all = sets.concat();
    let (mut low, mut high) = range(all.iter().copied()).ok_or("no value to count")?;
    if low == high {
        (low, high) = (low - 0.5, high + 0.5);
    }
    // Methods joins edges closer than 1e-8. A power of two is exact and keeps every bin.
    let scale = (high - low).log2().floor().exp2().recip();
    let scaled: Vec<f64> = all.iter().map(|value| value * scale).collect();
    let points = n4m::Context::new()
        .map_err(|error| error.to_string())
        .and_then(|context| {
            crate::methods::bin_points(&context, count, "uniform", &[low * scale, high * scale])
                .map_err(|error| error.to_string())
        })?;
    let mut scaled = scaled.into_iter();
    let counts = sets.iter().map(|set| {
        let mut counts = vec![0.0; count];
        let own = scaled.by_ref().take(set.len());
        own.for_each(|value| counts[points.partition_point(|point| *point <= value)] += 1.0);
        counts
    });
    let (counts, width) = (counts.collect(), (high - low) / count as f64);
    let centres = (0..count).map(|bin| low + (bin as f64 + 0.5) * width);
    Ok((centres.collect(), width, counts))
}

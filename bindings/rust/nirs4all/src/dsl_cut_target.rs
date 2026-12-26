//! A `y_processing` that cuts a measured target into classes at written points. The points
//! learn nothing from the data, so the cut comes before the run, which is a classification.
use super::dsl_pipeline::written;
use super::*;
use nirs4all_io_core::materialize::{DatasetPackage, PayloadBlock};

const CUT: &str = "n4m:preprocessing.resampling.range_discretizer";

/// Take the cut out of the steps, where an empty step keeps the place of the others, and
/// give its points. It is the first step on the target, before every model.
pub(super) fn take_cut(dsl: &mut Value) -> Result<Option<Vec<f64>>, String> {
    let Some(steps) = super::dsl_fold_file::steps(dsl) else {
        return Ok(None);
    };
    let on_target = |step: &Value| step.get("y_processing").is_some();
    let Some(at) = steps.iter().position(on_target) else {
        return Ok(None);
    };
    let mut operator = &steps[at]["y_processing"];
    if let Some([alone]) = operator.as_array().map(Vec::as_slice) {
        operator = alone;
    }
    if operator["class"] != CUT {
        return Ok(None);
    }
    if steps[..at]
        .iter()
        .any(|step| !written(step, "model").is_empty())
    {
        return Err(
            "`y_processing` cuts the target into classes after a model of the pipeline: \
                    write one pipeline for each of the two tasks"
                .into(),
        );
    }
    if steps[at + 1..].iter().any(on_target) {
        return Err(
            "`y_processing` cuts the target into classes, which no later step on the \
                    target can transform: remove that step"
                .into(),
        );
    }
    let edges = serde_json::from_value(operator["params"]["edges"].clone()).map_err(|_| {
        "`y_processing`: write the points of the cut in `edges`, a list of numbers".to_string()
    })?;
    steps[at] = Value::Null;
    Ok(Some(edges))
}

/// Replace the targets by the number of their interval.
pub(super) fn cut_targets(dataset: &mut DatasetPackage, edges: &[f64]) -> Result<(), String> {
    if dataset.task_type == "classification" {
        return Err(
            "`y_processing` cuts a target of numbers into classes, and the target of the \
                    dataset already has classes: remove the step"
                .into(),
        );
    }
    let blocks = dataset.partitions.values_mut();
    for (_, block) in blocks.flat_map(|part| &mut part.payloads) {
        if let PayloadBlock::TargetTable(table) = block {
            let cells = table.matrix.data.iter_mut().zip(&table.matrix.validity);
            let mut cells = cells.filter(|cell| *cell.1).collect::<Vec<_>>();
            let values = cells.iter().map(|cell| *cell.0).collect::<Vec<_>>();
            if values.is_empty() {
                continue;
            }
            let found =
                crate::methods::interval_between(edges, &values).map_err(|e| e.to_string())?;
            for (cell, class) in cells.iter_mut().zip(found) {
                *cell.0 = class;
            }
        }
    }
    dataset.task_type = "classification".into();
    Ok(())
}

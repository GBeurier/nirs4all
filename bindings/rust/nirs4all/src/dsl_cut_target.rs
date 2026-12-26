//! A `y_processing` that cuts a measured target into classes at written points. The points
//! learn nothing from the data, so the cut comes before the run, which is a classification.
use super::dsl_pipeline::written;
use super::*;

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

/// Take the steps that change the unit of the target out of a recipe that learns classes, which
/// have no unit. A step that makes classes stays: the compiler says what to write for it.
pub(super) fn take_units(dsl: &mut Value) -> bool {
    match dsl {
        Value::Array(steps) => steps
            .iter_mut()
            .fold(false, |any, step| take_units(step) | any),
        Value::Object(step) => match step.get("y_processing") {
            Some(operator) if operator.to_string().contains("discretizer") => false,
            Some(_) => {
                *dsl = Value::Null;
                true
            }
            None => step
                .values_mut()
                .fold(false, |any, inner| take_units(inner) | any),
        },
        _ => false,
    }
}

/// Replace the targets of a dataset record by the number of their interval.
pub(super) fn cut_targets(record: &mut Value, edges: &[f64]) -> Result<(), String> {
    fn numbers<'a>(cell: &'a mut Value, found: &mut Vec<&'a mut Value>) {
        match cell {
            Value::Array(cells) => cells.iter_mut().for_each(|cell| numbers(cell, found)),
            Value::Number(_) => found.push(cell),
            _ => {}
        }
    }
    let data = &mut record["dataset"];
    if data["task_type"] == "classification" {
        return Err(
            "`y_processing` cuts a target of numbers into classes, and the target of the \
             dataset already has classes: remove the step"
                .into(),
        );
    }
    let mut cells = Vec::new();
    numbers(&mut data["y"]["values"], &mut cells);
    let values = cells.iter().filter_map(|cell| cell.as_f64());
    let values = values.collect::<Vec<_>>();
    if !values.is_empty() {
        let found = crate::methods::interval_between(edges, &values).map_err(|e| e.to_string())?;
        for (cell, class) in cells.into_iter().zip(found) {
            *cell = (class as i64).into();
        }
    }
    data["y"]["dtype"] = "int64".into();
    data["task_type"] = "classification".into();
    Ok(())
}

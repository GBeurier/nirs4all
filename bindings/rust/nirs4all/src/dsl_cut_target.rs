//! A `y_processing` that cuts a measured target into classes, at written points or at points
//! learned once from the training rows of the run. The classes have one meaning in every fold,
//! so the cut comes before the run, which is a classification.
use super::*;
use crate::methods::host::{HostAction, HostRows, HostRun};
use crate::methods_contracts::{N4mManifest, N4mManifestMethod};
use dag_ml_core::{NumericMatrix, SampleId};

const RANGES: &str = "n4m:preprocessing.resampling.range_discretizer";
const BINS: &str = "n4m:preprocessing.resampling.kbins_discretizer";
/// Capability of a transformer of a host that answers the number of an interval.
const DISCRETIZER: &str = "discretizer";

/// The cut of a target step.
pub(super) struct Cut<'a> {
    params: BTreeMap<String, Value>,
    /// The method that learns the points; none for written points.
    learns: Option<&'a N4mManifestMethod>,
}

impl<'a> Cut<'a> {
    /// The cut of the step `step`, whose operator is `operator`; none for another step.
    pub(super) fn of(step: &Value, operator: &Value, manifest: &'a N4mManifest) -> Option<Self> {
        let class = operator["class"].as_str().or(operator.as_str())?;
        let method = |id: &str| {
            manifest
                .methods
                .iter()
                .find(|method| method.method_id == id)
        };
        let learns = match class {
            RANGES => None,
            BINS => Some(method(BINS.trim_start_matches("n4m:"))?),
            hosted => Some(method(hosted).filter(|m| m.capabilities.contains(DISCRETIZER))?),
        };
        let params = [&step["params"], &operator["params"]].into_iter();
        let params = params.filter_map(Value::as_object).flatten();
        let params = params.map(|(name, value)| (name.clone(), value.clone()));
        Some(Self {
            params: params.collect(),
            learns,
        })
    }

    /// Replace the targets of a dataset record by the number of their interval. The rows of
    /// `left_out` and the test rows teach nothing. The answer names learned points.
    pub(super) fn apply(
        &self,
        record: &mut Value,
        left_out: &BTreeMap<String, String>,
    ) -> Result<Option<String>, String> {
        let Some(method) = self.learns else {
            let edges = self.params.get("edges").unwrap_or(&Value::Null);
            return cut_targets(record, edges).map(|()| None);
        };
        refuse_classes(record)?;
        let data = &mut record["dataset"];
        let ids = data["sample_ids"].as_array().into_iter().flatten();
        let ids = ids.map(|id| id.as_str().unwrap_or_default());
        let parts = data["partitions"]["values"].as_array();
        let trains = |(row, id): (usize, &str)| {
            parts.is_none_or(|parts| parts[row] == "train") && !left_out.contains_key(id)
        };
        let trains = ids.enumerate().map(trains).collect::<Vec<_>>();
        let masks = data["target_mask"].get("values").cloned();
        let masks = masks.unwrap_or_default();
        let names = data["target_names"].as_array().cloned().unwrap_or_default();
        let rows = data["y"]["values"].as_array_mut();
        let rows = rows.ok_or("the targets of the dataset have no values")?;
        let width = rows
            .first()
            .map_or(0, |row| row.as_array().map_or(1, Vec::len));
        let mut told = Vec::new();
        for column in 0..width {
            fn cell(row: &mut Value, column: usize) -> Option<&mut Value> {
                match row {
                    Value::Array(cells) => cells.get_mut(column),
                    cell => Some(cell),
                }
            }
            let known = |row: usize| {
                let mask = &masks[row];
                mask.get(column).unwrap_or(mask) != &Value::Bool(false)
            };
            let cells = rows.iter_mut().enumerate().filter(|(row, _)| known(*row));
            let cells = cells.filter_map(|(row, cells)| {
                let cell = cell(cells, column)?;
                Some((trains[row], cell.as_f64()?, cell))
            });
            let mut cells = cells.collect::<Vec<_>>();
            let values = cells.iter().map(|(_, value, _)| *value);
            let values = values.collect::<Vec<_>>();
            let training = cells.iter().filter(|(trains, ..)| *trains);
            let training = training.map(|(_, value, _)| *value).collect::<Vec<_>>();
            if training.is_empty() {
                return Err("`y_processing` cuts the target, and no training row has one".into());
            }
            let (classes, points) = learn(method, &self.params, &training, &values)?;
            for ((_, _, cell), class) in cells.iter_mut().zip(classes) {
                **cell = (class as i64).into();
            }
            let name = names.get(column).and_then(Value::as_str);
            let name = name.filter(|_| width > 1);
            let name = name.map_or(String::new(), |name| format!(" of `{name}`"));
            let points = points.iter().map(f64::to_string).collect::<Vec<_>>();
            told.push(format!(
                "`y_processing` learned the points of its cut{name} once, from the {} training rows, before the folds: {}",
                training.len(),
                points.join(", ")
            ));
        }
        data["y"]["dtype"] = "int64".into();
        data["task_type"] = "classification".into();
        Ok(Some(told.join("; ")))
    }
}

/// The number of the interval of each of `values`, and the points between the intervals, both
/// learned from `training`.
fn learn(
    method: &N4mManifestMethod,
    params: &BTreeMap<String, Value>,
    training: &[f64],
    values: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if !method.capabilities.contains(DISCRETIZER) {
        let learned = method.learned_intervals(params, training, values);
        return learned.map_err(|e| e.to_string());
    }
    let column = |values: &[f64]| NumericMatrix {
        rows: values.len(),
        cols: 1,
        values: values.to_vec(),
    };
    let ids = |count| (0..count).map(|row| SampleId::new(format!("target:{row}")));
    let ids = ids(values.len()).collect::<Result<Vec<_>, _>>();
    let ids = ids.map_err(|e| e.to_string())?;
    let (training, asked) = (column(training), column(values));
    let rows = |x| HostRows {
        x: Some(x),
        sample_ids: &ids[..x.rows],
        ..HostRows::default()
    };
    let cut = HostRun::fit(&method.method_id, "transformer", params, rows(&training))?;
    let classes = cut.ask(HostAction::Transform, rows(&asked))?;
    if (classes.rows, classes.cols) != (values.len(), 1) {
        return Err(format!(
            "`{}` in `y_processing` needs one class number for each row: write `encode: ordinal`",
            method.method_id
        ));
    }
    let points = cut.learned().and_then(|points| points.get(0)).cloned();
    let points = serde_json::from_value(points.unwrap_or_default()).unwrap_or_default();
    Ok((classes.values, points))
}

fn refuse_classes(record: &Value) -> Result<(), String> {
    match record["dataset"]["task_type"] == "classification" {
        true => Err(
            "`y_processing` cuts a target of numbers into classes, and the target of the \
             dataset already has classes: remove the step"
                .into(),
        ),
        false => Ok(()),
    }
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

/// Replace the targets of a dataset record by the number of their interval between `edges`.
fn cut_targets(record: &mut Value, edges: &Value) -> Result<(), String> {
    let edges: Vec<f64> = serde_json::from_value(edges.clone()).map_err(|_| {
        "`y_processing`: write the points of the cut in `edges`, a list of numbers".to_string()
    })?;
    fn numbers<'a>(cell: &'a mut Value, found: &mut Vec<&'a mut Value>) {
        match cell {
            Value::Array(cells) => cells.iter_mut().for_each(|cell| numbers(cell, found)),
            Value::Number(_) => found.push(cell),
            _ => {}
        }
    }
    refuse_classes(record)?;
    let data = &mut record["dataset"];
    let mut cells = Vec::new();
    numbers(&mut data["y"]["values"], &mut cells);
    let values = cells.iter().filter_map(|cell| cell.as_f64());
    let values = values.collect::<Vec<_>>();
    if !values.is_empty() {
        let found = crate::methods::interval_between(&edges, &values).map_err(|e| e.to_string())?;
        for (cell, class) in cells.into_iter().zip(found) {
            *cell = (class as i64).into();
        }
    }
    data["y"]["dtype"] = "int64".into();
    data["task_type"] = "classification".into();
    Ok(())
}

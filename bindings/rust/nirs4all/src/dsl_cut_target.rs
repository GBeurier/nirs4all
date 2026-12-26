//! A `y_processing` that cuts a measured target into classes, at written points or at points
//! learned once from the training rows of the run. The classes have one meaning in every fold,
//! so the cut comes before the run, which is a classification.
use super::*;
use crate::methods::host::{HostAction, HostRows, HostRun};
use crate::methods_contracts::{N4mManifest, N4mManifestMethod};
use dag_ml_core::{NumericMatrix, SampleId};

/// The points of the cut, in the metadata of the campaign.
pub(crate) const CUT_POINTS: &str = "cut_points";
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

    /// The points of the cut: one list for every target column, or one list for each. The rows
    /// of `left_out` and the test rows teach nothing. With `units_once`, an independent unit
    /// teaches its target once, whatever its rows. The text names learned points.
    pub(super) fn points(
        &self,
        record: &Value,
        left_out: &BTreeMap<String, String>,
        units_once: bool,
    ) -> Result<(Vec<Vec<f64>>, Option<String>), String> {
        let Some(method) = self.learns else {
            let edges = self.params.get("edges").cloned().unwrap_or_default();
            let edges = serde_json::from_value(edges).map_err(|_| {
                "`y_processing`: write the points of the cut in `edges`, a list of numbers"
            })?;
            return Ok((vec![edges], None));
        };
        refuse_classes(record)?;
        let data = &record["dataset"];
        let ids = data["sample_ids"].as_array().into_iter().flatten();
        let ids = ids.map(|id| id.as_str().unwrap_or_default());
        let parts = data["partitions"]["values"].as_array();
        let trains = |(row, id): &(usize, &str)| {
            parts.is_none_or(|parts| parts[*row] == "train")
                && !left_out.contains_key(*id)
                && record["copy_of"][*row].is_null()
        };
        let trains = ids.enumerate().filter(trains).collect::<Vec<_>>();
        let (rows, masks) = (&data["y"]["values"], &data["target_mask"]["values"]);
        let units = data["independent_unit_ids"].as_array();
        let units = units.filter(|_| units_once);
        let width = rows[0].as_array().map_or(1, Vec::len);
        let (mut points, mut told) = (Vec::new(), Vec::new());
        for column in 0..width {
            let cell = |row: &'_ Value| row.get(column).unwrap_or(row).clone();
            let known = trains
                .iter()
                .filter(|(row, _)| cell(&masks[*row]) != Value::Bool(false));
            let known = known.filter_map(|(row, _)| Some((*row, cell(&rows[*row]).as_f64()?)));
            let mut taught = BTreeMap::new();
            let mut values = Vec::new();
            for (row, value) in known {
                let unit = units.and_then(|units| units[row].as_str());
                match unit.and_then(|unit| taught.insert(unit, value)) {
                    None => values.push(value),
                    Some(other) if other == value => {}
                    Some(_) => {
                        return Err(format!(
                            "the rows of the independent unit `{}` have two targets, and a unit counts once: give them one",
                            unit.unwrap_or_default()
                        ))
                    }
                }
            }
            let known = values;
            if known.is_empty() {
                return Err("`y_processing` cuts the target, and no training row has one".into());
            }
            let learned = learn(method, &self.params, &known)?;
            if learned.is_empty() {
                return Err("`y_processing` finds one interval in the target of the training rows: write the points of the cut in `edges` of `range_discretizer`".into());
            }
            let name = data["target_names"][column].as_str();
            let name = name.filter(|_| width > 1);
            let name = name.map_or(String::new(), |name| format!(" of `{name}`"));
            let words = learned.iter().map(f64::to_string).collect::<Vec<_>>();
            told.push(format!(
                "`y_processing` learned the points of its cut{name} once, from the {} training {}, before the folds: {}",
                known.len(),
                if units.is_some() { "units" } else { "rows" },
                words.join(", ")
            ));
            points.push(learned);
        }
        Ok((points, Some(told.join("; "))))
    }
}

/// The points between the intervals that `method` learns from `training`.
fn learn(
    method: &N4mManifestMethod,
    params: &BTreeMap<String, Value>,
    training: &[f64],
) -> Result<Vec<f64>, String> {
    let (classes, mut points) = if method.capabilities.contains(DISCRETIZER) {
        let ids = (0..training.len()).map(|row| SampleId::new(format!("target:{row}")));
        let ids = ids.collect::<Result<Vec<_>, _>>();
        let ids = ids.map_err(|e| e.to_string())?;
        let x = NumericMatrix {
            rows: training.len(),
            cols: 1,
            values: training.to_vec(),
        };
        let rows = || HostRows {
            x: Some(&x),
            sample_ids: &ids,
            ..HostRows::default()
        };
        let cut = HostRun::fit(&method.method_id, "transformer", params, rows())?;
        let classes = cut.ask(HostAction::Transform, rows())?;
        if (classes.rows, classes.cols) != (training.len(), 1) {
            return Err(format!(
                "`{}` in `y_processing` needs one class number for each row: write `encode: ordinal`",
                method.method_id
            ));
        }
        let points = cut.learned().and_then(|points| points.get(0)).cloned();
        let points = serde_json::from_value(points.unwrap_or_default());
        (classes.values, points.map_err(|e| e.to_string())?)
    } else {
        let learned = method.learned_intervals(params, training);
        learned.map_err(|e| e.to_string())?
    };
    // A point can be the value of a row. Its last digits must not move the row.
    for (index, point) in points.iter_mut().enumerate() {
        let rows = training.iter().zip(&classes);
        let (below, above) = rows.partition::<Vec<_>, _>(|(_, class)| **class <= index as f64);
        let below = below.iter().map(|(value, _)| **value);
        let above = above.iter().map(|(value, _)| **value);
        let (below, above) = (below.reduce(f64::max), above.reduce(f64::min));
        if let (Some(below), Some(above)) = (below, above) {
            if *point <= below || *point > above {
                *point = above;
            }
        }
    }
    points.dedup();
    Ok(points)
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

/// Replace the targets of a dataset record by the number of their interval between the points of
/// [`Cut::points`].
pub(crate) fn cut_targets(record: &mut Value, points: &[Vec<f64>]) -> Result<(), String> {
    refuse_classes(record)?;
    let data = &mut record["dataset"];
    let mut columns = Vec::<Vec<&mut Value>>::new();
    for row in data["y"]["values"].as_array_mut().into_iter().flatten() {
        let cells = match row {
            Value::Array(cells) => cells.as_mut_slice(),
            cell => std::slice::from_mut(cell),
        };
        columns.resize_with(columns.len().max(cells.len()), Vec::new);
        for (column, cell) in columns.iter_mut().zip(cells) {
            column.extend(cell.is_number().then_some(cell));
        }
    }
    for (index, cells) in columns.into_iter().enumerate() {
        let edges = points.get(index).or(points.first());
        let edges = edges.ok_or("`y_processing` has no point of its cut")?;
        let values = cells.iter().filter_map(|cell| cell.as_f64());
        let values = values.collect::<Vec<_>>();
        if values.is_empty() {
            continue;
        }
        let found = crate::methods::interval_between(edges, &values).map_err(|e| e.to_string())?;
        for (cell, class) in cells.into_iter().zip(found) {
            *cell = (class as i64).into();
        }
    }
    data["y"]["dtype"] = "int64".into();
    data["task_type"] = "classification".into();
    Ok(())
}

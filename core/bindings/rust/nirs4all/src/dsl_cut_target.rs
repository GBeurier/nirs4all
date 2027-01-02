//! A `y_processing` that cuts a measured target into classes, at written points or at points
//! learned once from the training rows of the run. The classes have one meaning in every fold,
//! so the cut comes before the run, which is a classification.
use super::*;
use crate::methods::host::{HostAction, HostRows, HostRun};
use crate::methods_contracts::{N4mManifest, N4mManifestMethod};
use dag_ml_core::{NumericMatrix, SampleId};
use nirs4all_io_core::dataset::{CheckedDataset, Column, NamesFrom, Target, TargetNames, Task};
use serde_json::json;

/// The points of the cut, in the metadata of the campaign.
pub(crate) const CUT_POINTS: &str = "cut_points";
/// The targets that have their own points in [`CUT_POINTS`], in the order of the lists.
pub(crate) const CUT_TARGETS: &str = "cut_targets";

/// The dataset with its measured target cut as the model of this campaign learned it.
pub(crate) fn cut_as_learned(
    data: &CheckedDataset,
    metadata: &BTreeMap<String, Value>,
) -> Result<CheckedDataset, String> {
    let Some(points) = metadata.get(CUT_POINTS) else {
        return Ok(data.clone());
    };
    let points: Vec<Vec<f64>> = Deserialize::deserialize(points).map_err(|e| e.to_string())?;
    let learned = metadata.get(CUT_TARGETS).map(Vec::<String>::deserialize);
    let learned = learned.transpose().map_err(|e| e.to_string())?;
    data.cut_targets(&points, &learned.unwrap_or_default(), &mut vec![])
}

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
        data: &CheckedDataset,
        left_out: &BTreeMap<String, String>,
        units_once: bool,
    ) -> Result<(Vec<Vec<f64>>, Option<String>), String> {
        refuse_classes(data)?;
        let Some(method) = self.learns else {
            let edges = self.params.get("edges").cloned().unwrap_or_default();
            let edges = serde_json::from_value(edges).ok();
            let edges = edges.filter(|edges: &Vec<f64>| edges.is_sorted_by(|a, b| a < b));
            let edges = edges.ok_or(
                "`y_processing`: write the points of the cut in `edges`, a list of numbers that rise",
            )?;
            return Ok((vec![edges], None));
        };
        let rows = &data.rows;
        let left_out = rows.places(left_out.keys().map(String::as_str));
        let left_out = left_out.into_iter().collect::<BTreeSet<_>>();
        let mut taught = rows.of_partition("train");
        taught.retain(|row| rows.copied(*row as usize).is_none() && !left_out.contains(row));
        let units = units_once && rows.units.is_some();
        let columns = data.known_targets(&taught, units_once)?;
        let width = columns.len();
        let (mut points, mut told) = (Vec::new(), Vec::new());
        for (column, known) in columns.into_iter().enumerate() {
            if known.is_empty() {
                return Err("`y_processing` cuts the target, and no training row has one".into());
            }
            let learned = learn(method, &self.params, &known)?;
            if learned.is_empty() {
                return Err("`y_processing` finds one interval in the target of the training rows: write the points of the cut in `edges` of `range_discretizer`".into());
            }
            let asked = self.params.get("n_bins").and_then(Value::as_u64);
            if let Some(asked) = asked.filter(|asked| *asked > learned.len() as u64 + 1) {
                return Err(format!(
                    "`y_processing` asks for {asked} classes, and the repeated values of the \
                     target leave {}: write a lower `n_bins`, or the points of the cut in `edges` \
                     of `range_discretizer`",
                    learned.len() + 1
                ));
            }
            let names = data.target.as_ref().map(|target| &target.names);
            let name = names.filter(|_| width > 1).map(|names| &names[column]);
            let name = name.map_or(String::new(), |name| format!(" of `{name}`"));
            let words = learned.iter().map(f64::to_string).collect::<Vec<_>>();
            told.push(format!(
                "`y_processing` learned the points of its cut{name} once, from the {} training {}, before the folds: {}",
                known.len(),
                if units { "units" } else { "rows" },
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
    if !method.capabilities.contains(DISCRETIZER) {
        let points = method.cut_points(params, training);
        return points.map_err(|error| error.to_string());
    }
    let ids = (0..training.len()).map(|row| SampleId::new(format!("target:{row}")));
    let ids = ids.collect::<Result<Vec<_>, _>>();
    let ids = ids.map_err(|e| e.to_string())?;
    let x = NumericMatrix {
        rows: training.len(),
        cols: 1,
        values: training.to_vec().into(),
    };
    let rows = || HostRows {
        x: Some(&x),
        sample_ids: &ids,
        ..HostRows::default()
    };
    let cut = HostRun::fit(&method.method_id, "transformer", params, rows())?;
    if cut.ask(HostAction::Transform, rows())?.cols != 1 {
        return Err(format!(
            "`{}` in `y_processing` needs one class number for each row: write `encode: ordinal`",
            method.method_id
        ));
    }
    let points = cut.learned().and_then(|points| points.get(0)).cloned();
    serde_json::from_value(points.unwrap_or_default()).map_err(|error| error.to_string())
}

fn refuse_classes(data: &CheckedDataset) -> Result<(), String> {
    match data.task == Some(Task::Classification) {
        true => Err(
            "`y_processing` cuts a target of numbers into classes, and the target of the \
             dataset already has classes: remove the step"
                .into(),
        ),
        false => Ok(()),
    }
}

/// The classes of new measured values, for a score of a prediction whose model cuts its target.
/// `prediction` is the answer of the model, `values` has a number or null for each row, or a
/// list of them, and `validity_mask` leaves values out. The answer is null without a cut.
pub fn scoring_targets(request: &Value) -> Result<Value, String> {
    let points = &request["prediction"][CUT_POINTS];
    if points.is_null() {
        return Ok(json!({"scoring": null}));
    }
    let points: Vec<Vec<f64>> =
        Deserialize::deserialize(points).map_err(|e| format!("`{CUT_POINTS}`: {e}"))?;
    let labels = |value: &Value| {
        Option::<Vec<String>>::deserialize(value)
            .map(Option::unwrap_or_default)
            .map_err(|e| e.to_string())
    };
    let names = labels(&request["target_names"])?;
    let learned = labels(&request["prediction"][CUT_TARGETS])?;
    if !learned.is_empty() && learned.len() != points.len() {
        return Err("each cut needs its target name".into());
    }
    let mut values = request["values"].clone();
    let rows = values.as_array().ok_or("`values` is a list of rows")?;
    let predicted = request["prediction"]["outputs"][0]["predictions"][0]["values"].as_array();
    if let Some(predicted) = predicted.filter(|predicted| predicted.len() != rows.len()) {
        let (given, wanted) = (rows.len(), predicted.len());
        return Err(format!(
            "{given} measured values for {wanted} predicted rows"
        ));
    }
    let width = |row: &Value| row.as_array().map_or(1, Vec::len);
    // One list of points cuts every target, so the predictions say how many there are.
    let first = predicted.unwrap_or(rows).first();
    let targets = match points.len() {
        1 if learned.is_empty() => first.map_or(1, width),
        _ if !names.is_empty() && names.len() < learned.len() => names.len(),
        targets => targets,
    };
    if let Some(row) = rows.iter().position(|row| width(row) != targets) {
        return Err(format!(
            "every row needs one measured value for each target of the model, {targets}, and the row {} has {}",
            row + 1,
            width(&rows[row])
        ));
    }
    let mut flags = request["validity_mask"].clone();
    let masks = labels(&request["mask_names"])?;
    let counted = request["counted_targets"] == true;
    let mut warnings = Vec::new();
    let counted_mask = request["counted_mask"] == true;
    if let Some(rows) = flags
        .as_array_mut()
        .filter(|_| counted_mask || !masks.is_empty())
    {
        // A mask follows the measured values. When only the cuts name them,
        // put those names in the order displayed by the measurements.
        let mut wanted = if names.is_empty() {
            learned.clone()
        } else {
            names.clone()
        };
        if counted && !learned.is_empty() {
            let cuts = named(&learned, learned.len(), false);
            let places = named(&[], targets, false).places_in(&cuts, &mut vec![])?;
            wanted = places.iter().map(|&at| learned[at].clone()).collect();
        }
        let width = if masks.is_empty() {
            targets
        } else {
            masks.len()
        };
        let masks = named(&masks, width, counted_mask);
        let order = named(&wanted, targets, false).places_in(&masks, &mut warnings)?;
        for cells in rows.iter_mut().filter_map(Value::as_array_mut) {
            if width != cells.len() {
                return Err("each mask column needs a name".into());
            }
            *cells = order.iter().map(|&at| cells[at].take()).collect();
        }
    }
    let valid = leave_out(&mut values, (!flags.is_null()).then_some(&flags), 2)?;
    let classes = measured(&values, targets, names, counted);
    let classes = classes.cut(&points, &learned, &mut warnings)?;
    let task = match points.iter().any(|points| points.len() > 1) {
        true => "multiclass_classification",
        false => "binary_classification",
    };
    // The classes have the shape of the measured values.
    let cells = values.as_array_mut().into_iter().flatten().enumerate();
    for (row, cell) in cells {
        let mut columns = classes.columns.iter().map(|cells| cells.cell(row).json());
        *cell = match cell {
            Value::Array(_) => columns.collect(),
            _ => columns.next().unwrap_or_default(),
        };
    }
    let mut answer =
        json!({"scoring": {"values": values, "validity_mask": valid, "task_type": task}});
    if !warnings.is_empty() {
        answer["warnings"] = json!(warnings);
    }
    Ok(answer)
}

/// Names as a request gives them: none when nobody named the targets.
fn named(names: &[String], width: usize, counted: bool) -> TargetNames {
    TargetNames {
        names: names.to_vec(),
        width,
        counted,
    }
}

/// The measured values of a request, whose rows all have `width` numbers or nulls.
fn measured(values: &Value, width: usize, names: Vec<String>, counted: bool) -> Target {
    let rows = || values.as_array().into_iter().flatten();
    let column = |at: usize| {
        let cells = rows().map(|row| row.get(at).unwrap_or(row).as_f64());
        let cells = cells.map(|cell| cell.unwrap_or(f64::NAN));
        Column::of_numbers(cells.collect::<Vec<_>>())
    };
    let names_from = match (names.is_empty(), counted) {
        (false, _) => NamesFrom::User,
        (true, true) => NamesFrom::Counted,
        (true, false) => NamesFrom::Nobody,
    };
    let shown = (0..width).map(|at| names.get(at).cloned().unwrap_or_else(|| format!("y{at}")));
    Target {
        columns: (0..width).map(column).collect(),
        names: shown.map(Into::into).collect(),
        names_from,
    }
}

/// Write null for each value whose flag is false. The answer says which values stay. `depth` is 2
/// for the list of rows, 1 for a row and 0 for a value.
fn leave_out(cell: &mut Value, flag: Option<&Value>, depth: u8) -> Result<Value, String> {
    if let (Value::Array(cells), 1..) = (&mut *cell, depth) {
        let flags = flag.map(|flag| flag.as_array().filter(|flags| flags.len() == cells.len()));
        let flags = flags.map(|flags| flags.ok_or("`validity_mask` needs one flag for each value"));
        let flags = flags.transpose()?;
        let cells = cells.iter_mut().enumerate();
        return cells
            .map(|(i, cell)| leave_out(cell, flags.map(|flags| &flags[i]), depth - 1))
            .collect();
    }
    if !cell.is_null() && !cell.is_number() {
        return Err(format!(
            "{cell} is not a measured value: write a number, or null for a missing one"
        ));
    }
    let valid = match flag {
        None => true,
        Some(flag) => flag
            .as_bool()
            .or_else(|| {
                [0.0, 1.0]
                    .contains(&flag.as_f64()?)
                    .then(|| flag.as_f64() == Some(1.0))
            })
            .ok_or_else(|| format!("a flag of `validity_mask` is true or false, and not {flag}"))?,
    };
    if !valid {
        *cell = Value::Null;
    }
    Ok(json!(!cell.is_null()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scored(values: Value, mask: Value) -> Result<Value, String> {
        let prediction = json!({"cut_points": [[10.0, 20.0]]});
        let request = json!({"prediction": prediction, "values": values, "validity_mask": mask});
        scoring_targets(&request).map(|mut answer| answer["scoring"].take())
    }

    #[test]
    fn counted_measurements_and_mask_warn_once() {
        let request = json!({
            "prediction":{"cut_points":[[1.],[100.]],"cut_targets":["ash","oil"]},
            "values":[[2.,3.]],"validity_mask":[[true,true]],"counted_targets":true,"counted_mask":true
        });
        let answer = scoring_targets(&request).unwrap();
        assert_eq!(answer["warnings"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn a_measured_value_that_is_left_out_has_no_class() {
        let answer = scored(json!([5, 10, null, 30]), json!([true, true, true, false])).unwrap();
        assert_eq!(answer["values"], json!([0, 1, null, null]));
        assert_eq!(answer["validity_mask"], json!([true, true, false, false]));
        assert_eq!(answer["task_type"], "multiclass_classification");
        let answer = scored(json!([[5], [30]]), json!([[1.0], [0]])).unwrap();
        assert_eq!(answer["values"], json!([[0], [null]]));
        for (mask, reason) in [
            (json!([true, null]), "and not null"),
            (json!([true, 0.5]), "and not 0.5"),
            (json!([true]), "one flag for each value"),
            (json!([[true], [true]]), "and not [true]"),
        ] {
            let error = scored(json!([5, 30]), mask).unwrap_err();
            assert!(error.contains(reason), "{error}");
        }
        assert!(scored(json!(["high"]), Value::Null).is_err());
    }

    #[test]
    fn each_target_has_its_points() {
        let prediction = json!({"cut_points": [[10.0], [1.0]], "outputs": [{"predictions": [
            {"values": [[0.0, 1.0], [1.0, 0.0]]}]}]});
        let ask =
            |values: Value| scoring_targets(&json!({"prediction": prediction, "values": values}));
        let answer = ask(json!([[5, 5], [11, 0]])).unwrap();
        assert_eq!(answer["scoring"]["values"], json!([[0, 1], [1, 0]]));
        assert_eq!(answer["scoring"]["task_type"], "binary_classification");
        let error = ask(json!([5, 11])).unwrap_err();
        assert!(error.contains("model, 2, and the row 1 has 1"), "{error}");
        assert!(ask(json!([[5, 5]]))
            .unwrap_err()
            .contains("2 predicted rows"));
        // One list of points serves every target, and the predictions say how many there are.
        let one = |predicted: Value, values: Value| {
            let prediction = json!({"cut_points": [[0.0]], "outputs": [{"predictions": [{"values": predicted}]}]});
            scoring_targets(&json!({"prediction": prediction, "values": values}))
        };
        for predicted in [json!([[1.0], [0.0]]), json!([1.0, 0.0])] {
            for values in [json!([[-1], [2, 1]]), json!([[-1, 10], [2, 1]])] {
                assert!(one(predicted.clone(), values)
                    .unwrap_err()
                    .contains("model, 1,"));
            }
            for values in [json!([[-1], [2]]), json!([-1, 2])] {
                assert!(one(predicted.clone(), values).is_ok());
            }
        }
        for nested in [json!([[[-1, 5]], [[2, 4]]]), json!([[[-1]], [[2]]])] {
            let error = one(json!([[1.0], [0.0]]), nested).unwrap_err();
            assert!(error.contains("not a measured value"), "{error}");
        }
        let two = json!([[1.0, 0.0], [0.0, 1.0]]);
        assert!(one(two.clone(), json!([[-1, 10], [2, 1]])).is_ok());
        assert!(one(two, json!([-1, 2])).is_err());
        let alone = json!({"prediction": {"cut_points": [[0.0]]}, "values": [[-1], [2, 1]]});
        assert!(scoring_targets(&alone).is_err());
        let named = json!({"prediction": {"cut_points": [[0.0]], "cut_targets": ["protein"]}, "values": [[1,2]]});
        assert!(scoring_targets(&named).is_err());
        let plain = json!({"prediction": {}, "values": [1]});
        assert_eq!(scoring_targets(&plain).unwrap(), json!({"scoring": null}));
    }
}

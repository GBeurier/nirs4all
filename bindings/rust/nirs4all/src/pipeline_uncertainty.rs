//! Conformal calibration of the model of a recipe run, with the operators of Methods or of
//! a host, on a labelled dataset that it never saw.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use dag_ml_core::{PortablePredictorPackage, TrainingInfluenceKind};
use nirs4all_io_core::public_dataset as io;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::conformal::{calibrate_n4a_predictions, load_n4a_calibration};
use crate::conformal_rows::{
    calibrate_predictions, ConformalOptions, ConformalRows, PredictionCalibration,
};
use crate::n4a::N4aMemoryBudget;
use crate::n4a_file::open_n4a_file;
use crate::n4a_owner_native::recipe_record;
use crate::pipeline_workflow::dsl_repetitions::one_row_per_sample;
use crate::pipeline_workflow::{predict_pipeline, validate_pipeline};

/// Calibrate the model of a run on the rows of `dataset`, or apply `calibration` to them.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ModelCalibration {
    /// The record of the run. A `.n4a` file can hold it instead.
    pub model: Option<Value>,
    pub dataset: Value,
    /// The rows of one partition of the dataset; every row without it.
    #[serde(default)]
    pub partition: Option<String>,
    /// The metadata columns are `unit` and `group_by`; the model gives `classes`.
    pub options: Option<ConformalOptions>,
    pub calibration: Option<Value>,
}

impl ModelCalibration {
    pub(crate) fn calibrate(
        &self,
        model: &Value,
        library: &Path,
        run_id: &str,
    ) -> Result<(ConformalRows, ConformalOptions), String> {
        let options = self.options.clone();
        let mut options = options.ok_or("a calibration needs `options`")?;
        let rows = self.rows(model, &mut options, library, run_id)?;
        let known = options.training_ids.get_or_insert_with(BTreeSet::new);
        known.extend(training_samples(model)?);
        Ok((rows, options))
    }

    pub(crate) fn apply(
        &self,
        model: &Value,
        calibration: &PredictionCalibration,
        library: &Path,
        run_id: &str,
    ) -> Result<Value, String> {
        let mut options = calibration.options.clone();
        calibration.apply(&self.rows(model, &mut options, library, run_id)?)
    }

    fn rows(
        &self,
        model: &Value,
        options: &mut ConformalOptions,
        library: &Path,
        run_id: &str,
    ) -> Result<ConformalRows, String> {
        let part = self.partition.as_deref();
        predicted_rows(model, &self.dataset, part, options, library, run_id)
    }
}

/// Calibrate the model of a run on a labelled dataset, or predict a dataset with its
/// calibration. With `archive`, a `.n4a` file holds the model; a calibration is then written
/// with the model to `destination`, and a prediction reads it from the file.
pub fn conformal_pipeline(
    request: &str,
    archive: Option<&Path>,
    destination: Option<&Path>,
    library: &Path,
    run_id: &str,
    budget: N4aMemoryBudget,
) -> Result<Value, String> {
    let request: ModelCalibration = serde_json::from_str(request).map_err(|e| e.to_string())?;
    if let Some(path) = archive {
        if request.model.is_some() {
            return Err("the file holds the model; leave `model` out".into());
        }
        let file = open_n4a_file(path, budget).map_err(|e| e.to_string())?;
        let model = recipe_record(&file).map_err(|e| e.to_string())?;
        return match (&request.options, &request.calibration, destination) {
            (Some(_), None, Some(destination)) => {
                let (rows, options) = request.calibrate(&model, library, run_id)?;
                calibrate_n4a_predictions(path, &rows, options, destination, budget)
                    .map(|calibration| json!(calibration))
            }
            (None, None, None) => {
                let calibration = load_n4a_calibration(path, budget)?;
                request.apply(&model, &calibration, library, run_id)
            }
            _ => Err("with an archive, give options and a destination, or a dataset alone".into()),
        };
    }
    if destination.is_some() {
        return Err("a destination needs the `.n4a` file of the model".into());
    }
    let model = request
        .model
        .as_ref()
        .ok_or("give the `model`, the record of a run")?;
    match (&request.options, &request.calibration) {
        (Some(_), None) => {
            let (rows, options) = request.calibrate(model, library, run_id)?;
            Ok(json!(calibrate_predictions(&rows, &options)?))
        }
        (None, Some(stored)) => {
            let calibration = PredictionCalibration::from_value(stored.clone())?;
            request.apply(model, &calibration, library, run_id)
        }
        _ => Err("give either options or a calibration".into()),
    }
}

/// Samples that fitted the model, and those whose score selected it. DAG-ML records the
/// selection of a single candidate too, which chose nothing.
pub(crate) fn training_samples(model: &Value) -> Result<BTreeSet<String>, String> {
    let package: PortablePredictorPackage = validate_pipeline(model)?;
    let searches = model["results"]["manifest"]["run"]["searches"].as_array();
    let searched = searches.is_some_and(|searches| !searches.is_empty());
    let variants = model["training_outcome"]["effective_plan"]["variants"].as_array();
    let chosen = searched || variants.is_some_and(|variants| variants.len() > 1);
    let mut samples = BTreeSet::new();
    let entries = package.training_influence.entries.iter();
    for entry in entries.filter(|e| chosen || e.kind != TrainingInfluenceKind::HpoSelection) {
        let ids = entry.physical_sample_ids.iter();
        samples.extend(ids.chain(&entry.origin_sample_ids).map(ToString::to_string));
    }
    Ok(samples)
}

/// Predict `dataset` with the model, and give its rows with their truth, unit and groups.
pub(crate) fn predicted_rows(
    model: &Value,
    dataset: &Value,
    partition: Option<&str>,
    options: &mut ConformalOptions,
    library: &Path,
    run_id: &str,
) -> Result<ConformalRows, String> {
    let request = json!({"model": model, "dataset": dataset});
    let answer = predict_pipeline(&request, library, run_id)?;
    let config = &model["config"];
    let source = config["source_id"].as_str().unwrap_or_default();
    let scans = config["repetitions"].as_u64().map(|count| count as usize);
    let reshaped = match scans {
        Some(_) => one_row_per_sample(dataset, &config["pipeline"]["dsl"], source, scans)?,
        None => None,
    };
    let record = match reshaped {
        Some(reshaped) => reshaped.record,
        None => io::normalize_dataset(dataset)?,
    };
    let labelled = Labelled::of(&record)?;
    let [output] = answer["outputs"].as_array().map_or(&[][..], Vec::as_slice) else {
        return Err("a calibration reads a model with one output".into());
    };
    let block = &output["predictions"][0];
    let classes = answer["class_labels"].as_array();
    let (block, targets) = match classes {
        None => (block, names(&block["target_names"])),
        Some(classes) => {
            options.classes.clone_from(classes);
            let probabilities = &answer["classification_probabilities"][0];
            if probabilities["values"].is_null() {
                return Err("this classifier gives no class probabilities, and its class sets need them; use a classifier with probabilities".into());
            }
            (probabilities, names(&block["target_names"]))
        }
    };
    let predictions: Vec<Vec<f64>> =
        serde_json::from_value(block["values"].clone()).map_err(|e| e.to_string())?;
    let kept = names(&block["sample_ids"]).into_iter().zip(predictions);
    let kept = kept.map(|(name, values)| {
        let at = labelled.place.get(name.as_str()).copied();
        let at = at.ok_or_else(|| format!("the prediction names an unknown sample {name}"))?;
        Ok((at, name, values))
    });
    let kept = kept.collect::<Result<Vec<_>, String>>()?;
    let kept = kept.into_iter().filter(|(at, ..)| {
        partition.is_none_or(|part| record["dataset"]["partitions"]["values"][*at] == part)
    });
    let (mut at, mut rows) = (Vec::new(), ConformalRows::default());
    for (row, name, values) in kept {
        at.push(row);
        rows.sample_ids.push(name);
        rows.predictions.push(values);
    }
    if at.is_empty() {
        let part = partition.unwrap_or("any");
        return Err(format!("the dataset has no row in the partition {part}"));
    }
    rows.origin_ids = Some(at.iter().map(|at| labelled.origins[*at].clone()).collect());
    rows.truth = labelled.truth(&at, &targets)?;
    rows.unit_ids = match &options.unit {
        Some(unit) => Some(labelled.units(&at, unit)?),
        None if labelled.raw["independent_unit_ids"].is_array() => {
            options.unit = Some(OWN_UNITS.into());
            Some(labelled.units(&at, OWN_UNITS)?)
        }
        None => None,
    };
    for column in &options.group_by {
        let cells = labelled.column(column)?;
        let cells = at.iter().map(|at| cells[*at].clone()).collect();
        rows.groups.insert(column.clone(), cells);
    }
    Ok(rows)
}

/// The unit that a dataset names itself.
const OWN_UNITS: &str = "independent_unit_ids";

fn names(value: &Value) -> Vec<String> {
    let names = value.as_array().into_iter().flatten();
    names.filter_map(Value::as_str).map(String::from).collect()
}

/// What a dataset says of its rows beside their spectra.
struct Labelled<'a> {
    raw: &'a Value,
    place: BTreeMap<&'a str, usize>,
    origins: Vec<String>,
}

impl<'a> Labelled<'a> {
    fn of(record: &'a Value) -> Result<Self, String> {
        let raw = &record["dataset"];
        let ids = raw["sample_ids"].as_array().ok_or("missing sample names")?;
        let ids = ids.iter().filter_map(Value::as_str);
        Ok(Self {
            raw,
            place: ids.enumerate().map(|(at, id)| (id, at)).collect(),
            origins: names(&record["origin_ids"]),
        })
    }

    /// The measured values of the targets that the model predicts, or none without `y`.
    fn truth(&self, at: &[usize], targets: &[String]) -> Result<Option<Vec<Vec<Value>>>, String> {
        let values = &self.raw["y"]["values"];
        if values.is_null() {
            return Ok(None);
        }
        let known = names(&self.raw["target_names"]);
        let column = |name: &String| match known.iter().position(|known| known == name) {
            Some(column) => Ok(column),
            // The one target of a new dataset can have another name.
            None if known.len() == 1 && targets.len() == 1 => Ok(0),
            None => Err(format!("the dataset has no target {name}")),
        };
        let columns = targets.iter().map(column).collect::<Result<Vec<_>, _>>()?;
        let mask = &self.raw["target_mask"]["values"];
        let cell = |values: &Value, row: usize, column: usize| match &values[row] {
            Value::Array(cells) => cells[column].clone(),
            cell => cell.clone(),
        };
        let row = |at: &usize| {
            let cells = columns.iter().map(|column| match cell(mask, *at, *column) {
                Value::Bool(false) => Value::Null,
                _ => cell(values, *at, *column),
            });
            cells.collect()
        };
        Ok(Some(at.iter().map(row).collect()))
    }

    fn column(&self, name: &str) -> Result<&'a Vec<Value>, String> {
        let columns = self.raw["metadata"].as_object();
        let found = columns.and_then(|columns| columns.get(name));
        found.and_then(Value::as_array).ok_or_else(|| {
            let columns = columns.into_iter().flat_map(|columns| columns.keys());
            let columns = columns.cloned().collect::<Vec<_>>().join(", ");
            format!("the dataset has no metadata column {name}; it has: {columns}")
        })
    }

    fn units(&self, at: &[usize], name: &str) -> Result<Vec<String>, String> {
        let cells = match name {
            OWN_UNITS => self.raw[OWN_UNITS].as_array(),
            _ => Some(self.column(name)?),
        };
        let cells = cells.ok_or("the dataset has no independent_unit_ids")?;
        let ids = self.raw["sample_ids"].as_array();
        let cell = |at: &usize| {
            let refusal = || {
                format!(
                    "sample {} has no {name}",
                    ids.map_or(&Value::Null, |i| &i[*at])
                )
            };
            io::metadata_text(&cells[*at]).ok_or_else(refusal)
        };
        at.iter().map(cell).collect()
    }
}
